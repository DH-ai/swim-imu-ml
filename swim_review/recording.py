"""Load immutable logger data, reconstruct relative motion, and edit review intervals."""
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np

from demo import simulation
from demo.fusion import Orientation
from demo.position import Position
from demo.telemetry import Metadata, Sample
from tools.session_io import BASE_FIELDS, LABELS, SOURCES, attach_units, new_output, read_recording


@dataclass(frozen=True)
class Pose:
    quaternion: np.ndarray | None
    position: np.ndarray | None
    angles: np.ndarray | None
    segment: int
    status: str


class Motion:
    """Use the bench filter and integrator, with a fresh origin after invalid data."""

    def __init__(self, meta):
        self.meta = meta
        self.orientation = Orientation(meta)
        self.position = Position(meta)
        self.segment = 0
        self.zero_pose = self.angles = None

    def reset(self):
        self.orientation.rezero()
        self.position.reset()
        self.zero_pose = self.angles = None
        self.segment += 1

    def seed(self, gravity_g, gyro_bias_dps):
        self.orientation.seed(gravity_g, gyro_bias_dps)
        self.zero_pose = self.orientation.estimate.fused

    def push(self, sample):
        previous = self.orientation.previous
        if max(map(abs, (*sample.accel, *sample.gyro))) >= 32113:
            self.reset()
            return Pose(None, None, None, self.segment, "Clipped sample · hold still to realign")
        if previous and (sample.index != previous.index + 1 or
                         not 0 < sample.t_us - previous.t_us <= 1_500_000 / self.meta.hz):
            self.reset()
        estimate = self.orientation.push(sample)
        displacement = self.position.update(sample, estimate, self.orientation.stationary,
                                            self.orientation.gyro_bias)
        if estimate is not None:
            if self.zero_pose is None:
                self.zero_pose = estimate.fused
            with catch_warnings():
                filterwarnings("ignore", message="Gimbal lock detected.*")
                angles = (self.zero_pose.inv() * estimate.fused).as_euler("xyz", degrees=True)
            if self.angles is not None:
                angles = self.angles + (angles - self.angles + 180) % 360 - 180
            self.angles = angles
        return Pose(estimate.fused.as_quat() if estimate else None,
                    np.asarray(displacement.xyz_m) if displacement else None,
                    self.angles if estimate else None,
                    self.segment, self.orientation.message)


@dataclass(frozen=True)
class Segment:
    start_us: int
    end_us: int
    label: str
    source: str
    trial_id: str
    kind: str = "length"

    @property
    def seconds(self):
        return (self.end_us - self.start_us) / 1_000_000


@dataclass
class Recording:
    name: str
    report: dict
    t_us: np.ndarray
    indexes: np.ndarray
    raw: np.ndarray
    quaternions: np.ndarray
    positions: np.ndarray
    angles: np.ndarray
    runs: np.ndarray

    def __post_init__(self):
        self.elapsed = (self.t_us - self.t_us[0]) / 1_000_000
        nominal_us = round(1_000_000 / self.report["target_hz"])
        footer = self.report.get("footer") or {}
        self.end_us = max(int(self.t_us[-1]) + 1, min(
            footer.get("acquired_until_us", int(self.t_us[-1]) + nominal_us),
            int(self.t_us[-1]) + nominal_us))
        self.duration = self.to_elapsed(self.end_us)
        self.accel = self.raw[:, :3] / self.report["accel_lsb_per_g"]
        self.gyro = self.raw[:, 3:] / self.report["gyro_lsb_per_deg_s"]
        breaks = np.flatnonzero((np.diff(self.indexes) != 1) |
                                (np.diff(self.elapsed) > 1.5 / self.report["target_hz"]))
        self.connected = np.ones(len(self.raw), dtype=bool)
        self.connected[breaks] = False

    def to_elapsed(self, t_us):
        return (t_us - int(self.t_us[0])) / 1_000_000

    def cursor(self, elapsed):
        return max(0, min(len(self.t_us) - 1, int(np.searchsorted(self.elapsed, elapsed, side="right")) - 1))

    def boundary(self, elapsed):
        if elapsed >= self.duration:
            return self.end_us
        after = int(np.searchsorted(self.elapsed, elapsed))
        if after == len(self.elapsed):
            return self.end_us
        if after and elapsed - self.elapsed[after - 1] <= self.elapsed[after] - elapsed:
            after -= 1
        return int(self.t_us[after])

    def check_segment(self, segment, others):
        if not int(self.t_us[0]) <= segment.start_us < segment.end_us <= self.end_us:
            raise ValueError("Pick a start and end inside this recording.")
        if (segment.label not in LABELS or segment.source not in SOURCES
                or (segment.source == "uncertain" and segment.label != "UNKNOWN")):
            raise ValueError("Uncertain intervals must use the Unknown label.")
        if segment.kind not in {"length", "stroke", "phase", "other"} or not segment.trial_id.strip():
            raise ValueError("Choose a segment type and enter a segment ID.")
        levels = {"length": 0, "stroke": 1, "phase": 2}
        for item in others:
            if segment.start_us >= item.end_us or item.start_us >= segment.end_us:
                continue
            if segment.kind == item.kind or "other" in (segment.kind, item.kind):
                raise ValueError("Intervals of the same type and other intervals cannot overlap.")
            parent, child = sorted((segment, item), key=lambda s: levels[s.kind])
            if not parent.start_us <= child.start_us < child.end_us <= parent.end_us:
                raise ValueError("A stroke or phase must fit entirely inside its enclosing interval.")
        if any(segment.trial_id == item.trial_id for item in others):
            raise ValueError("That segment ID is already in use.")


def load_recording(path, cancelled=None):
    path = Path(path)
    rows = []
    report = read_recording(path, on_sample=rows.append)
    sidecar = path.with_suffix(".EVT")
    if sidecar.exists() and path.suffix.lower() != ".evt":
        try:
            report["wireless_events"] = load_events(sidecar, report)
        except (OSError, ValueError):
            report.setdefault("warnings", []).append("Wireless event timestamps did not match this recording.")
    return reconstruct(path.name, report, rows, cancelled)


def load_events(path, report):
    """Accept the companion timestamps only if they agree with the raw file."""
    with path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream.read(4097).splitlines()]
    if (len(events) != 2 or any(not isinstance(item, dict) for item in events)
            or events[0].get("event") != "armed_reference" or events[1].get("event") != "closed"):
        raise ValueError("expected a completed wireless event log")
    reference, closed = events
    start, end, calibration = closed.get("start_us"), closed.get("capture_end_us"), reference.get("cal_us")
    first, last = report["first_t_us"], report["last_t_us"]
    if (type(reference.get("session")) is not int or
            f'S{reference["session"]:06d}' != report["session_id"] or
            any(type(value) is not int for value in (start, end, calibration, first, last)) or
            not 0 <= calibration <= start <= first <= last <= end or
            (report.get("footer") or {}).get("acquired_until_us") != end):
        raise ValueError("wireless event clock does not match the recording")
    gravity = reference.get("gravity_g")
    bias = reference.get("gyro_bias_dps")
    usable = all(isinstance(vector, list) and len(vector) == 3 and
                 all(type(item) in (int, float) and np.isfinite(item) for item in vector)
                 for vector in (gravity, bias))
    return {
        "calibration_us": calibration, **closed,
        "reference": (gravity, bias) if usable and .8 <= np.linalg.norm(gravity) <= 1.2 else None,
    }


def example_recording(cancelled=None):
    rows = [(s.t_us, s.index, *s.accel, *s.gyro) for s, _ in simulation.frames()]
    digest = hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()
    report = {"session_id": "EXAMPLE", "raw_sha256": digest, "status": "synthetic", "target_hz": 50,
              "accel_lsb_per_g": 4096, "gyro_lsb_per_deg_s": 32.8}
    return reconstruct("Synthetic bench example", report, rows, cancelled)


def reconstruct(name, report, rows, cancelled):
    if not rows:
        raise ValueError("This file contains no recoverable samples.")
    stamp = np.fromiter((row[0] for row in rows), dtype=np.uint64, count=len(rows))
    indexes = np.fromiter((row[1] for row in rows), dtype=np.int64, count=len(rows))
    raw = np.asarray([row[2:8] for row in rows], dtype=np.int16)
    quaternions = np.full((len(rows), 4), np.nan)
    positions = np.full((len(rows), 3), np.nan)
    angles = np.full((len(rows), 3), np.nan)
    runs = np.zeros(len(rows), dtype=int)
    motion = Motion(Metadata(report["target_hz"], report["accel_lsb_per_g"],
                             round(report["gyro_lsb_per_deg_s"] * 10)))
    reference = (report.get("wireless_events") or {}).get("reference")
    if reference is not None:
        motion.seed(*reference)
    for i, row in enumerate(rows):
        if i % 256 == 0 and cancelled and cancelled():
            return None
        pose = motion.push(Sample(row[0], row[1], row[2:5], row[5:8]))
        runs[i] = pose.segment
        if pose.quaternion is not None:
            quaternions[i] = pose.quaternion
        if pose.position is not None:
            positions[i] = pose.position
        if pose.angles is not None:
            angles[i] = pose.angles
    return Recording(name, report, stamp, indexes, raw, quaternions, positions, angles, runs)


def save_review(path, recording, segments, pool_length):
    data = {"schema": "swim-review-1", "session_id": recording.report["session_id"],
            "raw_sha256": recording.report["raw_sha256"], "recording_status": recording.report["status"],
            "pool_length_m": pool_length, "intervals": [asdict(item) for item in segments]}
    with new_output(path, encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_review(path, recording):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or any(
            data.get(key) != recording.report[key] for key in ("session_id", "raw_sha256")):
        raise ValueError("These annotations belong to a different recording.")
    pool_length = data.get("pool_length_m", 25)
    if type(pool_length) not in (int, float) or not 1 <= pool_length <= 200:
        raise ValueError("Pool length must be between 1 and 200 metres.")
    if not isinstance(data.get("intervals"), list):
        raise ValueError("No interval list found.")
    segments = []
    for item in data["intervals"]:
        if (not isinstance(item, dict) or any(type(item.get(key)) is not int for key in ("start_us", "end_us"))
                or any(not isinstance(item.get(key), str) for key in ("label", "source", "trial_id"))):
            raise ValueError("Each interval needs integer boundaries, a label, a source and an ID.")
        kind = item.get("kind", "length" if item["label"] in LABELS - {"REST", "TURN", "DRY_LAND"} else "other")
        segment = Segment(item["start_us"], item["end_us"], item["label"], item["source"],
                          item["trial_id"], kind)
        recording.check_segment(segment, segments)
        segments.append(segment)
    return sorted(segments, key=lambda item: item.start_us), pool_length


def export_segments(path, recording, segments):
    report = recording.report
    with new_output(path, newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((*BASE_FIELDS, "raw_sha256", "target_hz", "accel_lsb_per_g", "gyro_lsb_per_deg_s",
                         "recording_status", "trial_id", "label", "label_source", "segment_kind",
                         "segment_start_us", "segment_end_us"))
        for segment in segments:
            start, end = recording.t_us.searchsorted((segment.start_us, segment.end_us))
            for i in range(start, end):
                raw = tuple(map(int, recording.raw[i]))
                writer.writerow((report["session_id"], int(recording.t_us[i]), int(recording.indexes[i]), *raw,
                                 *attach_units(raw, report), report["raw_sha256"], report["target_hz"],
                                 report["accel_lsb_per_g"], report["gyro_lsb_per_deg_s"], report["status"],
                                 segment.trial_id, segment.label, segment.source, segment.kind,
                                 segment.start_us, segment.end_us))
