"""Measure manually trimmed strokes and classify their six-axis motion features."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.public_baseline import FEATURES, features
from tools.session_io import SWIM_LABELS, new_output


def crop(rec, segment):
    lo, hi = rec.t_us.searchsorted((segment.start_us, segment.end_us))
    if hi - lo < 2:
        raise ValueError("The trim needs at least two samples.")
    stamps = rec.t_us[lo:hi]
    period = 1e6 / rec.report["target_hz"]
    dt = np.diff(stamps)
    if (np.any(np.diff(rec.indexes[lo:hi]) != 1) or
            np.any((dt < .5 * period) | (dt > 1.5 * period)) or
            stamps[0] - segment.start_us > 1.5 * period or segment.end_us - stamps[-1] > 1.5 * period):
        raise ValueError("The trim crosses a sample gap.")
    if np.any(np.abs(rec.raw[lo:hi].astype(float)) >= 32113):
        raise ValueError("The trim contains clipped readings.")
    return slice(lo, hi)


def provenance(rec):
    if rec.report["status"] == "synthetic" or "SYNTHETIC" in rec.report.get("firmware", "").upper():
        return "synthetic"
    return "device"


def vector(rec, sl):
    return features(np.column_stack((rec.accel[sl] * 9.80665, np.deg2rad(rec.gyro[sl]))))


def measurements(rec, segment):
    sl = crop(rec, segment)
    result = dict(samples=sl.stop - sl.start, peak_accel_g=float(np.linalg.norm(rec.accel[sl], axis=1).max()),
                  peak_gyro_dps=float(np.linalg.norm(rec.gyro[sl], axis=1).max()))
    angles = rec.angles[sl]
    if np.isfinite(angles).all() and np.ptp(rec.runs[sl]) == 0:
        result.update(zip(("roll_span_deg", "pitch_span_deg", "yaw_span_deg"), np.ptp(angles, axis=0)))
        z = rec.positions[sl, 2]
        if np.isfinite(z).all():
            result["estimated_vertical_span_m"] = np.ptp(z)
    return result


def context(segment, marks, pool_length):
    result = {}
    parent = next((s for s in marks if s.kind == "length" and
                   s.start_us <= segment.start_us and segment.end_us <= s.end_us), None)
    if parent:
        result.update(length_id=parent.trial_id, seconds_into_length=(segment.start_us-parent.start_us)/1e6,
                      mean_length_speed_mps=pool_length / parent.seconds)
    if segment.kind == "stroke":
        peers = [s.seconds for s in marks if s != segment and s.kind == "stroke" and s.label == segment.label]
        if peers:
            result.update(peer_count=len(peers), duration_minus_style_median_s=segment.seconds-np.median(peers))
        result["phase_ids"] = ", ".join(s.trial_id for s in marks if s.kind == "phase" and
                                        segment.start_us <= s.start_us and s.end_us <= segment.end_us)
    return result


def describe(rec, segment, others, pool_length=25):
    m = measurements(rec, segment)
    c = context(segment, others, pool_length)
    lines = [f"{segment.seconds:.2f} s · {m['samples']} samples",
             f"Peak acceleration incl. gravity: {m['peak_accel_g']:.2f} g",
             f"Peak angular speed: {m['peak_gyro_dps']:.1f} °/s"]
    if "roll_span_deg" in m:
        lines.append("Rotation span (roll / pitch / yaw): "
                     "{roll_span_deg:.1f}° / {pitch_span_deg:.1f}° / {yaw_span_deg:.1f}°".format(**m))
    else:
        lines.append("Continuous fused orientation unavailable for this trim.")
    if "estimated_vertical_span_m" in m:
        lines.append("Estimated vertical span: {estimated_vertical_span_m:.3f} m (subject to drift)".format(**m))
    if "length_id" in c:
        lines.append("{length_id} · starts {seconds_into_length:.2f} s into length".format(**c))
        lines.append("Mean speed over marked length: {mean_length_speed_mps:.2f} m/s".format(**c))
    if c.get("phase_ids"):
        lines.append("Marked phases: " + c["phase_ids"])
    if "peer_count" in c:
        lines.append(f"Duration vs. median of {c['peer_count']} other {segment.label.lower()} strokes: "
                     f"{c['duration_minus_style_median_s']:+.2f} s")
    return "\n".join(lines)


def export_feedback(path, rec, marks, pool_length):
    selected = [s for s in marks if s.kind == "stroke"]
    if not selected:
        raise ValueError("Mark at least one stroke first.")
    fields = ("origin recording_sha256 stroke_id style label_source start_us end_us duration_s "
              "length_id seconds_into_length mean_length_speed_mps phase_ids samples peak_accel_g "
              "peak_gyro_dps roll_span_deg pitch_span_deg yaw_span_deg estimated_vertical_span_m "
              "peer_count duration_minus_style_median_s quality").split()
    with new_output(path, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for s in selected:
            row = dict(origin=provenance(rec), recording_sha256=rec.report["raw_sha256"], stroke_id=s.trial_id,
                       style=s.label, label_source=s.source, start_us=s.start_us, end_us=s.end_us,
                       duration_s=s.seconds, **context(s, marks, pool_length))
            try:
                row.update(measurements(rec, s))
                row["quality"] = "continuous" if "roll_span_deg" in row else "fused orientation unavailable"
            except ValueError as error:
                row["quality"] = str(error)
            writer.writerow(row)


META = ["origin", "recording_sha256", "stroke_id", "start_us", "end_us", "style", "label_source"]


def export_strokes(path, rec, marks):
    strokes = [s for s in marks if s.kind == "stroke"]
    if not strokes:
        raise ValueError("Mark at least one stroke first.")
    with new_output(path, newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(META + FEATURES)
        for s in strokes:
            try:
                values = vector(rec, crop(rec, s))
            except ValueError as error:
                raise ValueError(f"{s.trial_id}: {error}") from error
            writer.writerow([provenance(rec), rec.report["raw_sha256"], s.trial_id,
                             s.start_us, s.end_us, s.label, s.source, *values])


def train(paths):
    samples, labels, origins, intervals = [], [], set(), {}
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != META + FEATURES:
                raise ValueError("Select CSVs created with Export stroke features.")
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("A training row has missing or extra columns.")
                if row["style"] not in SWIM_LABELS or row["label_source"] == "uncertain":
                    continue
                digest = row["recording_sha256"]
                bounds = (int(row["start_us"]), int(row["end_us"]))
                if bounds[1] <= bounds[0]:
                    raise ValueError("Invalid stroke bounds.")
                intervals.setdefault(digest, []).append(bounds)
                origins.add(row["origin"])
                samples.append([float(row[key]) for key in FEATURES])
                labels.append(row["style"])
    for group in intervals.values():
        ordered = sorted(group)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Training exports contain overlapping or duplicate strokes from one recording.")
    if len(set(labels)) < 2:
        raise ValueError("Training requires marked strokes from at least two different swim styles.")
    if len(origins) != 1 or not origins <= {"synthetic", "device"}:
        raise ValueError("Train separately on synthetic examples and device recordings.")
    x = np.asarray(samples)
    if not np.isfinite(x).all():
        raise ValueError("Training features must be finite.")
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    centroids = {label: x[np.asarray(labels) == label].mean(axis=0).tolist() for label in sorted(set(labels))}
    return dict(format="swim-stroke-centroid-1", features=FEATURES, scale=scale.tolist(),
                centroids=centroids, origin=origins.pop(), recordings=sorted(intervals), counts=dict(Counter(labels)))


def load_model(path):
    with Path(path).open(encoding="utf-8") as stream:
        model = json.load(stream)
    if not isinstance(model, dict) or model.get("format") != "swim-stroke-centroid-1" or model.get("features") != FEATURES:
        raise ValueError("Unsupported stroke classifier file.")
    centers = model.get("centroids")
    if (not isinstance(centers, dict) or len(centers) < 2 or not set(centers) <= set(SWIM_LABELS)
            or model.get("origin") not in ("device", "synthetic") or not isinstance(model.get("recordings"), list)):
        raise ValueError("Invalid classifier metadata.")
    for v in [model.get("scale"), *centers.values()]:
        a = np.asarray(v, dtype=float)
        if a.shape != (len(FEATURES),) or not np.isfinite(a).all():
            raise ValueError("Invalid classifier feature vector.")
    if np.any(np.asarray(model["scale"], dtype=float) <= 0):
        raise ValueError("Invalid classifier scales.")
    return model


def predict(model, rec, segment):
    if model["origin"] != provenance(rec):
        raise ValueError("Classifier and recording must both be synthetic or both be device data.")
    sample = vector(rec, crop(rec, segment))
    return min(model["centroids"], key=lambda label:
               np.linalg.norm((sample - model["centroids"][label]) / model["scale"]))
