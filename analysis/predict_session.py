"""Apply a trained stroke classifier to a decoded logger recording."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from analysis.public_baseline import AXES, FEATURES, TARGETS, features
from tools.session_io import new_output

COLUMNS = ('ax_m_s2', 'ay_m_s2', 'az_m_s2', 'gx_deg_s', 'gy_deg_s', 'gz_deg_s')
RAW = ('ax_raw', 'ay_raw', 'az_raw', 'gx_raw', 'gy_raw', 'gz_raw')
WARNING = ('Experimental inference using a public-data model; sensor, placement and population domain shift '
           'are unvalidated. Predictions do not establish accuracy on this device.')


def validate_schema(schema):
    expected = {'schema_version': 1, 'axes': AXES, 'features': FEATURES,
                'units': ['m/s^2'] * 3 + ['rad/s'] * 3, 'sample_hz': 30,
                'window_samples': 180, 'stride_samples': 30,
                'labels': {str(k): v for k, v in TARGETS.items()}}
    if any(schema.get(k) != v for k, v in expected.items()):
        raise ValueError('Model schema does not match the supported public baseline')
    for key in ('acc_abs_limit', 'gyro_abs_limit'):
        if not isinstance(schema.get(key), (int, float)) or not np.isfinite(schema[key]) or schema[key] <= 0:
            raise ValueError(f'Invalid schema {key}')


def read_session(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = ('t_us', 'sample_index', *COLUMNS)
        if not reader.fieldnames or any(reader.fieldnames.count(k) != 1 for k in required):
            raise ValueError('Missing or duplicate required CSV columns')
        rows = list(reader)
        has_raw = all(reader.fieldnames.count(k) == 1 for k in RAW)
    if not rows:
        raise ValueError('Empty recording')
    try:
        t = np.array([int(r['t_us']) for r in rows], dtype=np.int64)
        idx = np.array([int(r['sample_index']) for r in rows], dtype=np.int64)
        values = np.array([[float(r[k]) for k in COLUMNS] for r in rows])
        rails = np.array([any(abs(int(r[k])) >= 32113 for k in RAW) for r in rows]) if has_raw else np.zeros(len(rows), dtype=bool)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Malformed CSV numeric field') from exc
    if (t < 0).any() or (idx < 0).any() or (np.diff(t) <= 0).any() or (np.diff(idx) <= 0).any():
        raise ValueError('Timestamps and sample indices must be nonnegative and strictly increasing')
    values[:, 3:] = np.deg2rad(values[:, 3:])
    return t, idx, values, rails, has_raw


def prepare(t, idx, values, rails, hz, schema):
    """Make independent contiguous segments; never filter across a gap or invalid row."""
    good = (np.isfinite(values).all(axis=1) & ~rails &
            (np.abs(values[:, :3]) <= schema['acc_abs_limit']).all(axis=1) &
            (np.abs(values[:, 3:]) <= schema['gyro_abs_limit']).all(axis=1))
    dt = np.diff(t)
    breaks = (np.diff(idx) != 1) | (dt < .5e6 / hz) | (dt > 1.5e6 / hz)
    starts = [0] + (np.flatnonzero(breaks | ~good[:-1] | ~good[1:]) + 1).tolist()
    ends = starts[1:] + [len(t)]
    segments = []
    rejected_timing_segments = 0
    for start, end in zip(starts, ends):
        if end - start < 2 or not good[start:end].all():
            continue
        if abs(np.median(np.diff(t[start:end])) - 1e6 / hz) > .1e6 / hz:
            rejected_timing_segments += 1
            continue
        # Resample jittered timestamps onto the nominal input grid, then apply a
        # polyphase anti-alias filter. Restrict output to observed time bounds.
        n = int(np.floor((t[end-1] - t[start]) * hz / 1e6)) + 1
        input_times = t[start] + np.arange(n) * (1e6 / hz)
        uniform = np.column_stack([np.interp(input_times, t[start:end], values[start:end, j]) for j in range(6)])
        sampled = resample_poly(uniform, 3, hz // 10, axis=0, padtype='line')
        times = t[start] + np.arange(len(sampled)) * (1e6 / 30)
        keep = times <= t[end-1]
        segments.append((times[keep], sampled[keep]))
    return segments, {'input_rows': len(t), 'invalid_rows': int((~good).sum()),
                      'discontinuities': int(breaks.sum()), 'segments': len(segments),
                      'rejected_timing_segments': rejected_timing_segments}


def run(csv_path, model_path, schema_path, output, hz):
    import joblib
    if hz not in (50, 100):
        raise ValueError('Input rate must be 50 or 100 Hz')
    csv_path, model_path, schema_path, output = map(Path, (csv_path, model_path, schema_path, output))
    schema = json.loads(schema_path.read_text())
    validate_schema(schema)
    # Joblib can execute code during loading; caller must trust this artifact.
    model = joblib.load(model_path)
    classes = [int(c) for c in model.classes_]
    if classes != schema.get('model_classes') or any(c not in TARGETS for c in classes):
        raise ValueError('Model classes do not match schema')
    t, idx, values, rails, has_raw = read_session(csv_path)
    segments, report = prepare(t, idx, values, rails, hz, schema)
    windows, covered = [], 0
    for times, samples in segments:
        mask = np.zeros(len(times), dtype=bool)
        for start in range(0, len(samples) - 179, 30):
            end = start + 180
            windows.append((times[start], times[end - 1], features(samples[start:end])))
            mask[start:end] = True
        covered += int(mask.sum())
    predictions = model.predict_proba(np.array([w[2] for w in windows])) if windows else []
    output.mkdir(parents=True, exist_ok=True)
    prediction_path, report_path = output / 'predictions.csv', output / 'coverage.json'
    if any(p.exists() or p.is_symlink() for p in (prediction_path, report_path)):
        raise FileExistsError('Prediction outputs already exist')
    with new_output(prediction_path, newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start_t_us', 'last_sample_t_us', 'prediction', *[f'probability_{TARGETS[c]}' for c in classes]])
        for (start, last, _), prob in zip(windows, predictions):
            writer.writerow([round(start), round(last), TARGETS[classes[int(np.argmax(prob))]], *map(float, prob)])
    report.update(warning=WARNING, input_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                  model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  schema_sha256=hashlib.sha256(schema_path.read_bytes()).hexdigest(), input_hz=hz,
                  rail_checks_available=has_raw, accepted_windows=len(windows),
                  covered_resampled_rows=covered, covered_duration_s_nominal=covered / 30,
                  segments_shorter_than_window=sum(len(times) < 180 for times, _ in segments),
                  resampled_rows=sum(len(times) for times, _ in segments))
    with new_output(report_path, encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='Decoded V1 or V2 logger CSV')
    parser.add_argument('--model', type=Path, required=True, help='Trusted model.joblib')
    parser.add_argument('--schema', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Separate output directory')
    parser.add_argument('--hz', type=int, choices=(50, 100), required=True, help='Logger rate from recording header')
    args = parser.parse_args()
    print(WARNING)
    run(args.csv, args.model, args.schema, args.output, args.hz)


if __name__ == '__main__':
    main()
