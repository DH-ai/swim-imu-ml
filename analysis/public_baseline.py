"""Train and evaluate a six-axis classifier on the Brunner swimming dataset."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from collections import Counter
import numpy as np

LABELS = {0: 'null', 1: 'freestyle', 2: 'breaststroke', 3: 'backstroke', 4: 'butterfly', 5: 'turn'}
TARGETS = {0: 'transition', 1: 'freestyle', 2: 'breaststroke', 3: 'backstroke', 4: 'butterfly'}
AXES = [f'{sensor}_{axis}' for sensor in ('ACC', 'GYRO') for axis in range(3)]
STATS = ('mean', 'std', 'min', 'max', 'median', 'iqr', 'rms')
FEATURES = [f'{stat}:{axis}' for stat in STATS for axis in AXES]
SOURCE = 'https://github.com/brunnergino/swimming-recognition-lap-counting'


def import_recording(path, acc_limit=160.0, gyro_limit=40.0):
    """Guard limits are exploratory SI-unit corruption checks, not saturation rails."""
    path = Path(path)
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        required = ['timestamp', 'label', *AXES]
        if not reader.fieldnames or any(reader.fieldnames.count(k) != 1 for k in required):
            raise ValueError(f'{path}: missing or duplicated required columns')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: empty recording')
    try:
        stamps = np.array([float(r['timestamp']) for r in rows])
        values = np.array([[float(r[k]) for k in AXES] for r in rows])
        raw_labels = np.array([float(r['label']) for r in rows])
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{path}: malformed numeric field') from exc
    if not np.isfinite(raw_labels).all() or not (raw_labels == np.floor(raw_labels)).all():
        raise ValueError(f'{path}: nonfinite or noninteger labels')
    labels = raw_labels.astype(int)
    documented = np.isin(labels, list(LABELS))
    finite = np.isfinite(values).all(axis=1) & np.isfinite(stamps)
    outlier = (np.abs(values[:, :3]) > acc_limit).any(axis=1) | (np.abs(values[:, 3:]) > gyro_limit).any(axis=1)
    good = finite & ~outlier & documented
    dt = np.diff(stamps) / 1e9
    breaks = ~np.isfinite(dt) | (dt < .5 / 30) | (dt > 1.5 / 30)
    audit = {'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
             'rows': len(rows), 'label_counts': dict(Counter(map(int, labels))),
             'undocumented_label_rows': int((~documented).sum()),
             'undocumented_labels': dict(Counter(map(int, labels[~documented]))),
             'nonfinite_rows': int((~finite).sum()), 'outlier_rows': int(outlier.sum()),
             'time_discontinuities': int(breaks.sum()), 'valid_rows': int(good.sum())}
    return stamps, values, labels, good, breaks, audit


def features(values):
    return np.concatenate([values.mean(0), values.std(0), values.min(0), values.max(0),
                           np.median(values, axis=0), np.percentile(values, 75, axis=0)-np.percentile(values, 25, axis=0),
                           np.sqrt(np.mean(values**2, axis=0))])


def windows(recording, purity=.75):
    stamps, values, labels, good, breaks, audit = recording
    result = []
    rejected = Counter()
    for start in range(0, len(labels)-179, 30):
        end = start + 180
        if not good[start:end].all():
            rejected['invalid_row'] += 1
            continue
        if breaks[start:end-1].any() or abs(np.median(np.diff(stamps[start:end])) / 1e9 - 1/30) > .1/30:
            rejected['timing'] += 1
            continue
        target = np.where(labels[start:end] == 5, 0, labels[start:end])
        counts = np.bincount(target, minlength=5)
        label = int(counts.argmax())
        if counts[label] / 180 < purity:
            rejected['mixed_label'] += 1
            continue
        result.append((features(values[start:end]), label, start, end))
    audit = dict(audit, accepted_windows=len(result), rejected_windows=dict(rejected),
                 candidate_windows=max(0, (len(labels)-180)//30+1),
                 accepted_window_labels=dict(Counter(r[1] for r in result)))
    # Union coverage avoids counting the same samples repeatedly in overlapping windows.
    covered = np.zeros(len(labels), dtype=bool)
    for _, _, start, end in result:
        covered[start:end] = True
    audit['covered_rows'] = int(covered.sum())
    audit['covered_duration_s_nominal'] = int(covered.sum()) / 30
    return result, audit


def split_swimmers(swimmers, seed=2026):
    groups = sorted(set(swimmers))
    if len(groups) < 3:
        raise ValueError('At least three swimmers are needed for train/validation/test partitions')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(.2 * len(groups))))
    n_val = max(1, int(round(.2 * len(groups))))
    return {'test': sorted(groups[:n_test]), 'validation': sorted(groups[n_test:n_test+n_val]),
            'train': sorted(groups[n_test+n_val:])}


def score(y, prediction):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    return {'accuracy': float(accuracy_score(y, prediction)),
            'macro_f1': float(f1_score(y, prediction, labels=list(TARGETS), average='macro', zero_division=0)),
            'classes': classification_report(y, prediction, labels=list(TARGETS), target_names=list(TARGETS.values()),
                                             output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(y, prediction, labels=list(TARGETS)).tolist(),
            'missing_reference_classes': [TARGETS[c] for c in TARGETS if c not in y]}


def run(root, output, source_revision, seed=2026, acc_limit=160., gyro_limit=40.):
    import joblib
    import sklearn
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    root, output = Path(root), Path(output)
    paths = sorted(root.glob('*/*.csv'))
    if not paths:
        raise ValueError('Expected processed_30hz_relabeled/<swimmer>/*.csv')
    partitions = split_swimmers([p.parent.name for p in paths], seed)
    by_group = {g: split for split, groups in partitions.items() for g in groups}
    data = {split: [] for split in partitions}
    audits = []
    for path in paths:
        rows, audit = windows(import_recording(path, acc_limit, gyro_limit))
        group = path.parent.name
        split = by_group[group]
        audit.update(swimmer=group, partition=split)
        audits.append(audit)
        data[split].extend((x, y, group) for x, y, _, _ in rows)
    if any(not rows for rows in data.values()):
        raise ValueError('One or more partitions have no accepted windows; inspect input coverage')
    x_train = np.array([r[0] for r in data['train']])
    y_train = np.array([r[1] for r in data['train']])
    if len(set(y_train)) < 2:
        raise ValueError('Training partition needs at least two classes')
    model = Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(C=1., max_iter=2000, random_state=seed))])
    candidates = {'logistic': model, 'random_forest': RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=seed)}
    validation_x = np.array([r[0] for r in data['validation']])
    validation_y = np.array([r[1] for r in data['validation']])
    selection = {}
    for name, candidate in candidates.items():
        candidate.fit(x_train, y_train)
        selection[name] = score(validation_y, candidate.predict(validation_x))
    selected = max(candidates, key=lambda name: selection[name]['macro_f1'])
    model = candidates[selected]
    majority = int(np.bincount(y_train, minlength=6).argmax())
    report = {'scope': 'External processed public data; window metrics are correlated; no custom-device accuracy claim.',
              'source': SOURCE, 'source_revision': source_revision, 'seed': seed, 'partitions': partitions,
              'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__},
              'qa': audits, 'selection': {'selected': selected, 'validation_scores': selection, 'rule': 'Highest validation macro-F1; logistic wins ties; no refit on validation'}, 'evaluations': {}}
    for split, rows in data.items():
        x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); pred = model.predict(x)
        groups = np.array([r[2] for r in rows])
        report['evaluations'][split] = {'windows': len(rows), 'model': score(y, pred),
             'training_majority_control': score(y, np.full(len(y), majority)),
             'by_swimmer': {g: score(y[groups == g], pred[groups == g]) for g in sorted(set(groups))},
             'candidates': {name: score(y, candidate.predict(x)) for name, candidate in candidates.items()}}
    schema = {'schema_version': 1, 'axes': AXES, 'units': ['m/s^2']*3+['rad/s']*3,
              'features': FEATURES, 'sample_hz': 30, 'window_samples': 180, 'stride_samples': 30,
              'purity': .75, 'labels': TARGETS, 'original_labels': LABELS, 'target_mapping': {0:0, 1:1, 2:2, 3:3, 4:4, 5:0}, 'acc_abs_limit': acc_limit, 'gyro_abs_limit': gyro_limit,
              'timestamp_unit': 'ns', 'model_classes': model.classes_.tolist(),
              'selected_estimator': selected, 'feature_preprocessing': ('StandardScaler fitted on training swimmers only' if selected == 'logistic' else 'No scaling; forest uses unscaled features'),
              'inference': 'Use features() on finite, QA-valid 180x6 SI-unit arrays. Load only trusted joblib artifacts.',
              'source_revision': source_revision}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / 'model.joblib')
    (output / 'schema.json').write_text(json.dumps(schema, indent=2)+'\n')
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-revision', required=True, help='Exact upstream checkout commit SHA')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--acc-limit', type=float, default=160.)
    parser.add_argument('--gyro-limit', type=float, default=40.)
    args = parser.parse_args()
    if not (np.isfinite(args.acc_limit) and np.isfinite(args.gyro_limit) and args.acc_limit > 0 and args.gyro_limit > 0):
        parser.error('QA limits must be finite and positive')
    run(args.data_root, args.output, args.source_revision, args.seed, args.acc_limit, args.gyro_limit)

if __name__ == '__main__':
    main()
