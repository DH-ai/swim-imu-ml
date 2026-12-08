"""Compare wrist IMU stroke classifiers across paired mounting conditions."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.signal import periodogram
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools.session_io import RAW_FIELDS, SWIM_LABELS, UNIT_FIELDS, new_output

PROVENANCE = {"planned_timing", "swimmer_report", "mentor_approved_observation"}
VARIANTS = ("axes", "magnitude", "accel_magnitude", "train_majority")
Z30 = np.array([
    [np.sqrt(3) / 2, -0.5, 0], [0.5, np.sqrt(3) / 2, 0], [0, 0, 1],
])


@dataclass
class Trial:
    participant: str
    visit: str
    mount: str
    name: str
    label: str
    digest: str
    quality_flags: list
    rows: list

    def group(self, grouping):
        return (self.participant, self.visit) if grouping == "visit" else (self.participant,)


def load_trials(paths, labels, speed):
    trials = []
    recordings = []
    inputs = set()
    for path in paths:
        matches = {}
        identity = None
        last = (-1, -1)
        with Path(path).open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {
                "raw_sha256", "participant_id", "visit_id", "mounting_orientation",
                "intended_speed", "session_quality_flags", "trial_id", "label",
                "label_source", "t_us", "sample_index", *RAW_FIELDS, *UNIT_FIELDS,
            }
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} is missing annotated CSV columns")
            for row in reader:
                metadata = tuple(row[field] for field in (
                    "raw_sha256", "participant_id", "visit_id", "mounting_orientation",
                    "intended_speed", "session_quality_flags",
                ))
                if identity is None:
                    identity = metadata
                    digest, participant, visit, mount, effort, flag_text = identity
                    flags = json.loads(flag_text)
                    if len(digest) != 64 or not participant or not visit or not isinstance(flags, list):
                        raise ValueError(f"{path}: invalid recording metadata")
                if metadata != identity:
                    raise ValueError(f"{path}: expected one recording with constant metadata per CSV")
                t_us, index = int(row["t_us"]), int(row["sample_index"])
                if t_us <= last[0] or index <= last[1]:
                    raise ValueError(f"{path}: samples are out of order")
                last = (t_us, index)
                if (effort != speed or mount not in ("A", "B") or row["label"] not in labels or
                        row["label_source"] not in PROVENANCE):
                    continue
                name = row["trial_id"]
                if not name:
                    raise ValueError(f"{path} has a labeled sample with no trial ID")
                if name not in matches:
                    matches[name] = Trial(participant, visit, mount, name, row["label"], digest, flags, [])
                trial = matches[name]
                if trial.label != row["label"]:
                    raise ValueError(f"{path}: one trial ID has multiple stroke labels")
                units = tuple(float(row[field]) for field in UNIT_FIELDS)
                peak = max(abs(int(row[field])) for field in RAW_FIELDS)
                if not all(np.isfinite(units)):
                    raise ValueError(f"{path}: non-finite inertial value")
                trial.rows.append((t_us, index, peak, *units))
        if identity is None:
            raise ValueError(f"{path} has no decoded samples")
        if digest in inputs:
            raise ValueError(f"{path}: raw SHA-256 already supplied")
        inputs.add(digest)
        trials.extend(matches.values())
        eligible_condition = effort == speed and mount in ("A", "B")
        recordings.append({
            "raw_sha256": digest, "participant_id": participant, "visit_id": visit,
            "mount": mount, "speed": effort, "eligible_condition": eligible_condition,
            "eligible_trial_count": len(matches),
        })
    return trials, recordings


def describe_signals(signals, hz):
    lower, upper = np.percentile(signals, (25, 75), axis=0)
    freqs, power = periodogram(signals, fs=hz, window="hann", axis=0, detrend="constant")
    band = (freqs >= 0.25) & (freqs <= 3)
    part = power[band]
    total = power.sum(axis=0)
    fraction = np.divide(part.sum(axis=0), total, out=np.zeros_like(total), where=total > 1e-18)
    peak = np.where(part.max(axis=0) > 1e-18, freqs[band][part.argmax(axis=0)], 0)
    return np.ravel(np.column_stack([signals.mean(axis=0), signals.std(axis=0),
                                    upper - lower, peak, fraction]))


def windows(trial, options):
    coverage = {"participant_id": trial.participant, "visit_id": trial.visit, "mount": trial.mount,
                "trial_id": trial.name, "raw_sha256": trial.digest, "label": trial.label,
                "eligible_labeled_samples": len(trial.rows), "candidate_windows": 0,
                "rejected_clipping": 0, "rejected_rate": 0, "contiguity_breaks": 0,
                "accepted_windows": 0, "session_quality_flags": trial.quality_flags}
    if trial.quality_flags:
        return {}, coverage
    data = np.asarray(trial.rows)
    time = (data[:, 0] - data[0, 0]) / 1e6
    delta = np.diff(time)
    boundaries = np.flatnonzero(
        (np.diff(data[:, 1]) != 1) | (delta > 1.5 / options.hz) | (delta < 0.5 / options.hz)
    ) + 1
    coverage["contiguity_breaks"] = len(boundaries)
    out = defaultdict(list)
    size = round(options.window_s * options.hz)
    stride = round(options.stride_s * options.hz)
    edges = np.r_[0, boundaries, len(time)]
    for start, end in zip(edges, edges[1:]):
        for lo in range(start, end - size + 1, stride):
            hi = lo + size
            coverage["candidate_windows"] += 1
            if np.any(data[lo:hi, 2] >= 32113):
                coverage["rejected_clipping"] += 1
                continue
            t = time[lo:hi]
            if not 0.9 <= np.median(np.diff(t)) * options.hz <= 1.1:
                coverage["rejected_rate"] += 1
                continue
            grid = np.linspace(t[0], t[-1], size)
            hz = (size - 1) / (t[-1] - t[0])
            axes = np.column_stack([np.interp(grid, t, data[lo:hi, i]) for i in range(3, 9)])
            magnitudes = np.column_stack([np.linalg.norm(axes[:, :3], axis=1),
                                          np.linalg.norm(axes[:, 3:], axis=1)])
            out["axes"].append(describe_signals(axes, hz))
            out["magnitude"].append(describe_signals(magnitudes, hz))
            out["accel_magnitude"].append(describe_signals(magnitudes[:, :1], hz))
            out["train_majority"].append([0])
            if options.synthetic_rotation and trial.mount == "A":
                rotated = np.column_stack([axes[:, :3] @ Z30.T, axes[:, 3:] @ Z30.T])
                rotated_magnitudes = np.column_stack([np.linalg.norm(rotated[:, :3], axis=1),
                                                      np.linalg.norm(rotated[:, 3:], axis=1)])
                out["synthetic_axes"].append(describe_signals(rotated, hz))
                out["synthetic_magnitude_error"].append(float(np.max(np.abs(rotated_magnitudes - magnitudes))))
            coverage["accepted_windows"] += 1
    return out, coverage


def evaluate_predictions(predictions, labels):
    stats = {}
    for variant in VARIANTS:
        stats[variant] = {}
        for mount in ("A", "B"):
            rows = [row for row in predictions if row["variant"] == variant and row["mount"] == mount]
            if not rows:
                stats[variant][mount] = None
                continue
            actual = [row["actual"] for row in rows]
            predicted = [row["predicted"] for row in rows]
            precision, recall, _, counts = precision_recall_fscore_support(
                actual, predicted, labels=labels, zero_division=0)
            stats[variant][mount] = {
                "trial_count": len(rows), "accuracy": accuracy_score(actual, predicted),
                "macro_f1": f1_score(actual, predicted, labels=labels, average="macro", zero_division=0),
                "confusion_matrix_actual_rows": confusion_matrix(actual, predicted, labels=labels).tolist(),
                "per_class": {label: {"precision": float(p), "recall": float(r), "trial_count": int(n)}
                              for label, p, r, n in zip(labels, precision, recall, counts)},
            }
    return stats


def contrasts(stats):
    if not stats["magnitude"]["A"] or not stats["magnitude"]["B"]:
        return None
    diffs = {mount: stats["magnitude"][mount]["macro_f1"] - stats["axes"][mount]["macro_f1"]
             for mount in ("A", "B")}
    return {"h1_remount_penalty_reduction": diffs["B"] - diffs["A"], "magnitude_minus_axes": diffs,
            "h2_magnitude_minus_accel_only_B": stats["magnitude"]["B"]["macro_f1"] -
            stats["accel_magnitude"]["B"]["macro_f1"]}


def run(options):
    trials, recordings = load_trials(options.csv, options.styles, options.speed)
    eligible = [recording for recording in recordings if recording["eligible_condition"]]
    participants = {recording["participant_id"] for recording in eligible}
    if options.group == "visit":
        groups = sorted({(recording["participant_id"], recording["visit_id"]) for recording in eligible})
    else:
        groups = sorted((participant,) for participant in participants)
    if options.group == "visit" and len(participants) > 1:
        raise ValueError("visit grouping represents a single swimmer; use --group participant for multiple swimmers")
    result = {"status": "insufficient_paired_folds", "grouping": options.group, "class_order": options.styles,
              "speed_condition": options.speed, "target_hz": options.hz, "window_s": options.window_s,
              "stride_s": options.stride_s, "input_count": len(options.csv),
              "eligible_trial_count_before_quality_filter": len(trials),
              "folds": [], "recording_coverage": recordings, "trial_coverage": [], "trial_predictions": []}
    coverage_by_trial = {}
    synthetic = []
    for group in groups:
        # Determine raw trial membership before generating any overlapping windows.
        train_trials = [trial for trial in trials if trial.group(options.group) != group and trial.mount == "A"]
        test_trials = [trial for trial in trials if trial.group(options.group) == group]
        train, test = [], []
        for target, selected in ((train, train_trials), (test, test_trials)):
            for trial in selected:
                features, coverage = windows(trial, options)
                coverage_by_trial[trial.digest, trial.name] = coverage
                if features:
                    target.append((trial, features))
        fold = {"held_out_group": group, "training_trials": len(train), "test_trials": len(test)}
        result["folds"].append(fold)
        expected = set(options.styles)
        missing = {"training_A": sorted(expected - {trial.label for trial, _ in train})}
        for mount in ("A", "B"):
            missing[f"test_{mount}"] = sorted(expected - {trial.label for trial, _ in test if trial.mount == mount})
        if any(missing.values()):
            fold["missing_classes"] = missing
            continue
        model_rows = []
        for variant in VARIANTS:
            x = np.concatenate([features[variant] for _, features in train])
            y = np.concatenate([[trial.label] * len(features[variant]) for trial, features in train])
            weights = np.concatenate([
                np.full(len(features[variant]), 1 / len(features[variant])) for _, features in train
            ])
            weights /= weights.mean()
            if variant == "train_majority":
                model = DummyClassifier(strategy="most_frequent").fit(x, y, sample_weight=weights)
            else:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1500))
                model.fit(x, y, standardscaler__sample_weight=weights,
                          logisticregression__sample_weight=weights)
            for trial, features in test:
                probabilities = model.predict_proba(features[variant]).mean(axis=0)
                prediction = str(model.classes_[probabilities.argmax()])
                model_rows.append({
                    "variant": variant, "held_out_group": group, "participant_id": trial.participant,
                    "visit_id": trial.visit, "mount": trial.mount, "trial_id": trial.name,
                    "raw_sha256": trial.digest, "actual": trial.label, "predicted": prediction,
                    "probability_by_class": dict(zip(model.classes_.tolist(), probabilities.tolist())),
                })
                if variant == "axes" and options.synthetic_rotation and trial.mount == "A":
                    rotated = model.predict_proba(features["synthetic_axes"]).mean(axis=0)
                    synthetic.append({"raw_sha256": trial.digest, "trial_id": trial.name,
                                      "actual": trial.label, "original": prediction,
                                      "rotated": str(model.classes_[rotated.argmax()]),
                                      "max_magnitude_delta": max(features["synthetic_magnitude_error"])})
        fold["metrics"] = evaluate_predictions(model_rows, options.styles)
        fold["contrasts"] = contrasts(fold["metrics"])
        result["trial_predictions"].extend(model_rows)
    result["trial_coverage"] = list(coverage_by_trial.values())
    scores = evaluate_predictions(result["trial_predictions"], options.styles)
    result["paired_folds_scored"] = sum("metrics" in fold for fold in result["folds"])
    result["metrics"] = scores
    result["contrasts"] = contrasts(scores)
    if result["paired_folds_scored"]:
        result["status"] = "all_folds_scored" if result["paired_folds_scored"] == len(groups) else "partial_coverage"
    if options.synthetic_rotation:
        result["synthetic_heldout_A_rotation_about_sensor_z_30deg"] = synthetic
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="one annotated CSV per recording")
    parser.add_argument("--output", required=True, help="new JSON report file")
    parser.add_argument("--styles", required=True, nargs="+", choices=SWIM_LABELS)
    parser.add_argument("--speed", required=True, help="exact intended_speed field value")
    parser.add_argument("--group", choices=("visit", "participant"), default="visit")
    parser.add_argument("--hz", type=int, choices=(50, 100), default=100)
    parser.add_argument("--window-s", type=float, default=4)
    parser.add_argument("--stride-s", type=float, default=2)
    parser.add_argument("--synthetic-rotation", action="store_true")
    options = parser.parse_args()
    if len(set(options.styles)) != len(options.styles) or len(options.styles) < 2:
        parser.error("supply two or more distinct ordered classes")
    if not np.isfinite([options.window_s, options.stride_s]).all() or not (
            options.window_s >= 2 and 1 / options.hz <= options.stride_s <= options.window_s):
        parser.error("window must be at least 2 s; stride must be one sample or longer and no greater than the window")
    try:
        report = run(options)
        with new_output(options.output, encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        print(f'{report["status"]}; paired folds scored: {report["paired_folds_scored"]}')
    except (OSError, ValueError) as error:
        parser.exit(2, f"analysis: {error}\n")


if __name__ == "__main__":
    main()
