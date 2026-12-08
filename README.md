# Swim IMU ML

Train and evaluate swimming-stroke classifiers from wrist accelerometer and gyroscope signals. The code runs offline and accepts the Brunner dataset or Swim IMU logger recordings.

## Setup

Run the examples from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 joblib==1.6.0
```

## Train the public baseline

Use a separate checkout of the [Brunner et al. swimming dataset](https://github.com/brunnergino/swimming-recognition-lap-counting). Its `processed_30hz_relabeled` directory should contain one folder per swimmer. Set `DATA_REPO` to the root of that checkout and use a fresh output directory for each run.

```sh
DATA_REPO=/path/to/swimming-recognition-lap-counting
python -m analysis.public_baseline "$DATA_REPO/data/processed_30hz_relabeled" \
  --source-revision "$(git -C "$DATA_REPO" rev-parse HEAD)" \
  --output ../swim-imu-output/public-baseline
```

Training splits by swimmer before it creates overlapping six-second windows. Validation macro-F1 selects between logistic regression and a random forest. The output contains `model.joblib`, `schema.json`, and `report.json`.

## Predict on a logger recording

Decode a V1 or V2 BIN file and use the sampling rate reported by the decoder. Use a model and schema from the same trusted training run.

```sh
OUT=../swim-imu-output
mkdir -p "$OUT"
python tools/decode_session.py /path/to/session.BIN "$OUT/session.csv"
python -m analysis.predict_session "$OUT/session.csv" --hz 100 \
  --model "$OUT/public-baseline/model.joblib" \
  --schema "$OUT/public-baseline/schema.json" \
  --output "$OUT/session-predictions"
```

Predictions use boot-relative timestamps and 30 Hz windows. Performance on the custom logger requires a separate evaluation with independently labeled swims.

## Analyze labeled trials

Use `tools/label_session.py` to add interval labels and provenance from a recording manifest. The comparison below groups by visit and evaluates fixed-axis and magnitude features on paired mounting conditions. Supply independently labeled trials for both mounts, with a trial ID for each length.

```sh
python -m analysis.compare_strokes /path/to/labeled/*.csv \
  --styles FREESTYLE BACKSTROKE BREASTSTROKE --speed comfortable --hz 100 \
  --output ../swim-imu-output/remount.json
```

Use `python -m analysis.periodicity --help` to estimate signal periodicity in a continuous logger interval.
