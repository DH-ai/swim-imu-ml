"""Version 1 and 2 binary recovery, inspection, and raw-safe CSV export."""
from array import array
from bisect import bisect_right
from contextlib import contextmanager
import csv
from datetime import date
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
from struct import Struct
import tempfile
import zlib

HEADER = Struct("<8sHHIIIHHIIBBBB16sII")
FRAME = Struct("<4sHHII")
SAMPLE = Struct("<QI6h")
FUSED_SAMPLE = Struct("<QI6h7fHH")
SAMPLE_LAYOUTS = {1: SAMPLE, 2: FUSED_SAMPLE}
FUSION_FLAGS = {"valid": 1, "new_reference": 2, "timing_gap": 4, "accel_near_rail": 8, "gyro_near_rail": 16}
FUSION_FIELDS = (
    "device_qw", "device_qx", "device_qy", "device_qz",
    "device_linear_x_m_s2", "device_linear_y_m_s2", "device_linear_z_m_s2",
    "device_fusion_flags", "device_gravity_weight",
)
DONE = Struct("<8IQ")
DONE_FIELDS = (
    "slots", "read_errors", "stale", "missed", "overflow", "written",
    "peak_queue_approx", "max_data_sync_us", "acquired_until_us",
)
RAW_FIELDS = ("ax_raw", "ay_raw", "az_raw", "gx_raw", "gy_raw", "gz_raw")
UNIT_FIELDS = ("ax_m_s2", "ay_m_s2", "az_m_s2", "gx_deg_s", "gy_deg_s", "gz_deg_s")
BASE_FIELDS = ("session_id", "t_us", "sample_index") + RAW_FIELDS + UNIT_FIELDS
LABEL_FIELDS = (
    "raw_sha256", "participant_id", "visit_id", "recording_date", "intended_style",
    "placement", "wrist_side", "mounting_orientation", "intended_speed",
    "trial_id", "label", "label_source", "session_quality_flags",
)
SOURCES = {
    "planned_timing", "swimmer_report", "mentor_approved_observation", "signal_inferred", "uncertain",
}
SWIM_LABELS = ("FREESTYLE", "BACKSTROKE", "BREASTSTROKE", "BUTTERFLY")
LABELS = set(SWIM_LABELS) | {"REST", "TURN", "DRY_LAND", "UNKNOWN"}


def read_header(blob):
    if len(blob) < HEADER.size:
        raise ValueError("truncated recording header")
    (magic, version, size, session, hz, odr, accel_range, gyro_range, accel_scale,
     gyro_scale_x10, address, identity, dlpf, reserved, firmware, reset, crc) = HEADER.unpack_from(blob)
    if magic != b"SWIMIMU1" or version not in SAMPLE_LAYOUTS or size != HEADER.size:
        raise ValueError("unsupported recording magic, version, or header length")
    if zlib.crc32(blob[:size - 4]) != crc:
        raise ValueError("recording header CRC mismatch")
    if (reserved or not 1 <= session <= 999999 or hz == 0 or odr == 0 or
            min(accel_scale, gyro_scale_x10, accel_range, gyro_range) <= 0):
        raise ValueError("invalid recording header fields")
    return {
        "format_version": version, "session_id": f"S{session:06d}",
        "firmware": firmware.rstrip(b"\0").decode("ascii"),
        "target_hz": hz, "sensor_hz": odr, "accel_range_g": accel_range,
        "gyro_range_deg_s": gyro_range, "accel_lsb_per_g": accel_scale,
        "gyro_lsb_per_deg_s": gyro_scale_x10 / 10, "i2c_address": f"0x{address:02x}",
        "sensor_identity": f"0x{identity:02x}", "dlpf": dlpf, "esp_reset_reason": reset,
        "timestamp_unit": "microseconds since boot, before I2C transaction",
        "calibration": "raw uncorrected; sidecar calibration only if measured",
        "sample_bytes": SAMPLE_LAYOUTS[version].size,
        "device_fusion": "gyro_accel_v1, relative yaw, session-relative frame" if version == 2 else None,
    }


def frame_at(blob, offset, layout):
    if offset + FRAME.size > len(blob):
        return None
    magic, count, reserved, length, crc = FRAME.unpack_from(blob, offset)
    if reserved or not (
        (magic == b"DATA" and 1 <= count <= 40 and length == count * layout.size) or
        (magic == b"DONE" and count == 0 and length == DONE.size)
    ):
        return None
    start = offset + FRAME.size
    end = start + length
    if end > len(blob):
        return None
    payload = blob[start:end]
    if zlib.crc32(payload, zlib.crc32(blob[offset:offset + 12])) != crc:
        return None
    return magic, payload, end


def increasing_records(payload, last_time, last_index, layout):
    samples = list(layout.iter_unpack(payload))
    for t_us, index, *_ in samples:
        if t_us <= last_time or index <= last_index:
            return None
        last_time, last_index = t_us, index
    return samples


def next_frame(blob, offset):
    # Scan bounded slices once each, including a three-byte overlap for magic.
    while offset < len(blob):
        stop = min(offset + 65536, len(blob))
        block = blob[offset:min(stop + 3, len(blob))]
        hits = [block.find(magic) for magic in (b"DATA", b"DONE")]
        candidates = [hit for hit in hits if hit >= 0]
        if candidates:
            return offset + min(candidates)
        offset = stop
    return len(blob)


def percentile(values, q):
    index = (len(values) - 1) * q
    low = int(index)
    return values[low] + (values[math.ceil(index)] - values[low]) * (index - low)


def describe(intervals):
    if not intervals:
        return None
    values = sorted(intervals)
    return {name: percentile(values, q) for name, q in
            (("min", 0), ("p05", 0.05), ("median", 0.5), ("p95", 0.95), ("max", 1))}


def read_recording(path, on_header=None, on_sample=None, *, include_fusion=False):
    """Scan a read-only recording and optionally stream decoded raw rows to a caller."""
    with Path(path).open("rb") as file:
        if os.fstat(file.fileno()).st_size < HEADER.size:
            raise ValueError("truncated recording header")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as blob:
            header = read_header(blob)
            sha = hashlib.sha256(blob).hexdigest()
            if on_header:
                on_header(header, sha)
            return scan_frames(blob, header, sha, on_sample, include_fusion)


def scan_frames(blob, header, sha, on_sample, include_fusion):
    layout = SAMPLE_LAYOUTS[header["format_version"]]
    fused = layout == FUSED_SAMPLE
    fusion_counts = dict.fromkeys(FUSION_FLAGS, 0)
    fusion_counts.update(invalid_payload=0, gravity_paused=0)
    offset = HEADER.size
    count = 0
    last_time = last_index = -1
    first_time = first_index = None
    bad_start = None
    bad_regions = []
    gaps = []
    gap_count = 0
    missing = 0
    adjacent = array("Q")
    all_intervals = array("Q")
    rails = [0] * 6
    near_fs = [0] * 6
    footer = None
    warnings = []
    trailing = 0
    while offset < len(blob):
        frame = frame_at(blob, offset, layout)
        records = None
        if frame and frame[0] == b"DATA":
            records = increasing_records(frame[1], last_time, last_index, layout)
            if records is None:
                frame = None
        if frame is None:
            if bad_start is None:
                bad_start = offset
            offset = next_frame(blob, offset + 1)
            continue
        if bad_start is not None:
            bad_regions.append({"start_byte": bad_start, "end_byte": offset})
            bad_start = None
        magic, payload, offset = frame
        if magic == b"DONE":
            footer = dict(zip(DONE_FIELDS, DONE.unpack(payload)))
            trailing = len(blob) - offset
            if trailing:
                warnings.append("extra bytes after completion footer")
            break
        for row in records:
            t_us, index, *channels = row[:8]
            if first_time is None:
                first_time, first_index = t_us, index
            else:
                all_intervals.append(t_us - last_time)
                if index == last_index + 1:
                    adjacent.append(t_us - last_time)
            if index > last_index + 1:
                gap_count += 1
                missing += index - last_index - 1
                if len(gaps) < 100:
                    gaps.append([last_index + 1, index])
            for i, channel in enumerate(channels):
                rails[i] += channel in (-32768, 32767)
                near_fs[i] += abs(channel) >= 32113
            count += 1
            last_time, last_index = t_us, index
            if fused:
                fusion = fusion_values(row[8:])
                flags = row[-2]
                for name, bit in FUSION_FLAGS.items():
                    fusion_counts[name] += bool(flags & bit) if name != "valid" else fusion[0] is not None
                fusion_counts["invalid_payload"] += bool(flags & FUSION_FLAGS["valid"]) and fusion[0] is None
                fusion_counts["gravity_paused"] += fusion[-1] == 0
            if on_sample:
                on_sample(row if include_fusion else row[:8])
    if bad_start is not None:
        bad_regions.append({"start_byte": bad_start, "end_byte": len(blob)})
    if bad_regions:
        warnings.append("invalid, truncated, or out-of-order frame bytes skipped")
    if not count:
        warnings.append("no usable samples")
    if footer:
        accounted = sum(footer[key] for key in ("written", "read_errors", "stale", "missed", "overflow"))
        if (footer["written"] != count or footer["slots"] != accounted or
                footer["slots"] < last_index + 1 or footer["acquired_until_us"] < last_time or
                missing > footer["slots"] - footer["written"]):
            warnings.append("completion counters disagree with recovered data")
        missing += max(0, footer["slots"] - last_index - 1)
    else:
        warnings.append("no valid completion footer; end-of-recording loss is unknown")
    span = None if first_time is None else (last_time - first_time) / 1e6
    status = "interrupted"
    if footer:
        status = "damaged" if bad_regions or trailing or "completion counters disagree with recovered data" in warnings else "complete"
    return {
        **header, "raw_sha256": sha, "status": status, "sample_count": count,
        "first_t_us": first_time, "last_t_us": None if last_time < 0 else last_time,
        "first_index": first_index, "last_index": None if last_index < 0 else last_index,
        "duration_s": span, "effective_hz": (count - 1) / span if span else None,
        "adjacent_dt_us": describe(adjacent), "all_dt_us": describe(all_intervals),
        "known_missing_slots": missing, "gap_count_before_last_sample": gap_count,
        "gap_ranges_before_last_sample_limit_100": gaps, "invalid_byte_regions": bad_regions,
        "rail_hits_by_axis": dict(zip(RAW_FIELDS, rails)),
        "near_full_scale_hits_by_axis": dict(zip(RAW_FIELDS, near_fs)),
        "device_fusion_counts": fusion_counts if fused else None,
        "footer": footer, "warnings": warnings,
    }


def load_manifest(path):
    with Path(path).open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    fields = (
        "session_id", "raw_sha256", "participant_id", "visit_id", "recording_date",
        "intended_style", "placement", "wrist_side", "mounting_orientation",
        "intended_speed", "notes",
    )
    for field in fields:
        value = manifest.get(field)
        if not isinstance(value, str) or (field != "notes" and not value.strip()):
            raise ValueError(f"manifest {field} must be a string")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest["raw_sha256"]):
        raise ValueError("manifest raw_sha256 must be 64 lowercase hexadecimal digits")
    if not re.fullmatch(r"S[0-9]{6}", manifest["session_id"]):
        raise ValueError("manifest session_id must use S000001 format")
    date.fromisoformat(manifest["recording_date"])
    if manifest["wrist_side"] not in ("left", "right"):
        raise ValueError("manifest wrist_side must be left or right")
    duration = manifest.get("trial_duration_s")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("manifest trial_duration_s must be a positive finite number")
    for field in ("interruptions", "quality_flags"):
        if not isinstance(manifest.get(field), list) or not all(
            isinstance(value, str) and value.strip() for value in manifest[field]
        ):
            raise ValueError(f"manifest {field} must be a list of strings")
    if not isinstance(manifest.get("intervals"), list):
        raise ValueError("manifest intervals must be a list")
    for item in manifest["intervals"]:
        if not isinstance(item, dict):
            raise ValueError("each interval must be a JSON object")
        start, end = item.get("start_us"), item.get("end_us")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("intervals require integer 0 <= start_us < end_us")
        label, source, trial = item.get("label"), item.get("source"), item.get("trial_id")
        if (not isinstance(label, str) or label not in LABELS or
                not isinstance(source, str) or source not in SOURCES or
                not isinstance(trial, str) or not trial.strip()):
            raise ValueError("interval requires a supported label, provenance, and trial_id")
        if source == "uncertain" and label != "UNKNOWN":
            raise ValueError("uncertain intervals must be labeled UNKNOWN")
    manifest["intervals"].sort(key=lambda item: item["start_us"])
    for first, second in zip(manifest["intervals"], manifest["intervals"][1:]):
        if first["end_us"] > second["start_us"]:
            raise ValueError("manifest intervals must not overlap")
    return manifest


def fusion_values(record):
    qw, qx, qy, qz, lx, ly, lz, flags, weight = record
    quaternion = (qw, qx, qy, qz)
    linear = (lx, ly, lz)
    valid_pose = (flags & FUSION_FLAGS["valid"] and weight <= 1000 and
                  all(math.isfinite(value) for value in quaternion) and
                  abs(sum(value * value for value in quaternion) - 1) < 0.01)
    if not valid_pose:
        return (None,) * 7 + (flags, None)
    if flags & FUSION_FLAGS["accel_near_rail"] or not all(math.isfinite(value) for value in linear):
        linear = (None,) * 3
    return quaternion + linear + (flags, weight / 1000)


def attach_units(channels, header):
    g = 9.80665 / header["accel_lsb_per_g"]
    dps = 1 / header["gyro_lsb_per_deg_s"]
    return tuple(value * g for value in channels[:3]) + tuple(value * dps for value in channels[3:])


@contextmanager
def new_output(path, **open_options):
    """Publish a complete derived artifact without replacing any existing path."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    mode = open_options.pop("mode", "w")
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **open_options) as file:
        scratch = file.name
    try:
        with open(scratch, mode, **open_options) as file:
            yield file
        os.link(scratch, path)
    finally:
        os.unlink(scratch)


def export_csv(recording, output, manifest_path=None):
    manifest = load_manifest(manifest_path) if manifest_path else None
    intervals = manifest["intervals"] if manifest else []
    starts = [item["start_us"] for item in intervals]
    interval_counts = [0] * len(starts)
    header = None
    sha = None
    with new_output(output, newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        def set_header(value, digest):
            nonlocal header, sha
            header, sha = value, digest
            if manifest and (manifest["session_id"] != header["session_id"] or manifest["raw_sha256"] != sha):
                raise ValueError("manifest session ID or SHA-256 does not match the raw recording")
            device_fields = FUSION_FIELDS if header["format_version"] == 2 else ()
            writer.writerow(BASE_FIELDS + device_fields + (LABEL_FIELDS if manifest else ()))

        def write_row(sample):
            t_us, index, *channels = sample[:8]
            row = (header["session_id"], t_us, index, *channels, *attach_units(channels, header))
            if header["format_version"] == 2:
                row += fusion_values(sample[8:])
            if manifest:
                target = bisect_right(starts, t_us) - 1
                interval = intervals[target] if target >= 0 else None
                if interval and t_us < interval["end_us"]:
                    interval_counts[target] += 1
                    annotation = interval["trial_id"], interval["label"], interval["source"]
                else:
                    annotation = "", "UNKNOWN", "uncertain"
                row += (sha, *(manifest[key] for key in LABEL_FIELDS[1:9]), *annotation,
                        json.dumps(manifest["quality_flags"], separators=(",", ":")))
            writer.writerow(row)

        report = read_recording(recording, set_header, write_row, include_fusion=True)
    if manifest:
        report["manifest_interval_coverage"] = [
            {**interval, "sample_count": count}
            for interval, count in zip(intervals, interval_counts)
        ]
    return report
