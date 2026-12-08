"""Describe signal periodicity in one clean interval on the recording boot clock."""
import argparse
import json

import numpy as np
from scipy.signal import butter, correlate, find_peaks, periodogram, sosfiltfilt

from tools.session_io import new_output, read_recording


def estimate(rows, hz, gyro_scale, low, high):
    if len(rows) < hz * 8:
        raise ValueError("need at least eight seconds of continuous data")
    data = np.asarray(rows, dtype=np.int64)
    time = (data[:, 0] - data[0, 0]) / 1e6
    dt = np.diff(time)
    if (np.any(np.diff(data[:, 1]) != 1) or np.any(dt < 0.5 / hz) or
            np.any(dt > 1.5 / hz) or not 0.9 <= np.median(dt) * hz <= 1.1):
        raise ValueError("interval contains sequence gaps or irregular timing")
    if np.any(np.abs(data[:, 2:]) >= 32113):
        raise ValueError("interval contains near-full-scale readings")
    grid = np.arange(0, time[-1], 1 / hz)
    gyro = np.column_stack([np.interp(grid, time, data[:, col]) for col in (5, 6, 7)])
    signal = np.linalg.norm(gyro, axis=1) / gyro_scale
    filtered = sosfiltfilt(butter(3, high, fs=hz, output="sos"), signal)
    centered = filtered - filtered.mean()
    spread = float(centered.std())
    if spread <= 1e-8:
        raise ValueError("no varying angular-rate magnitude was available")
    peaks, _ = find_peaks(filtered, distance=max(1, int(hz / high)), prominence=0.5 * spread)
    peak_intervals = np.diff(peaks) / hz
    consistent = peak_intervals[(peak_intervals >= 1 / high) & (peak_intervals <= 1 / low)]
    frequency, energy = periodogram(centered, fs=hz, window="hann")
    band = np.flatnonzero((frequency >= low) & (frequency <= high))
    if len(band) == 0:
        raise ValueError("frequency band contains no spectral bins")
    acf = correlate(centered, centered, mode="full", method="fft")[len(centered) - 1:]
    acf /= acf[0]
    options, _ = find_peaks(acf)
    options = options[(options / hz >= 1 / high) & (options / hz <= 1 / low) & (acf[options] > 0)]
    strongest = options[acf[options].argmax()] if len(options) else None
    return {
        "band_hz": [low, high], "gyro_magnitude_dominant_frequency_hz": float(frequency[band[energy[band].argmax()]]),
        "autocorrelation_peak_lag_s": float(strongest / hz) if strongest is not None else None,
        "autocorrelation_peak": float(acf[strongest]) if strongest is not None else None,
        "median_accepted_inter_peak_s": float(np.median(consistent)) if len(consistent) else None,
        "detected_signal_peaks_s_from_segment_start": grid[peaks].tolist(),
        "accepted_inter_peak_count": int(len(consistent)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--end-us", type=int, required=True)
    parser.add_argument("--min-hz", type=float, default=0.25)
    parser.add_argument("--max-hz", type=float, default=3)
    parser.add_argument("--output", required=True)
    options = parser.parse_args()
    if not 0 <= options.start_us < options.end_us:
        parser.error("require 0 <= start-us < end-us")
    if not 0 < options.min_hz < options.max_hz < 25:
        parser.error("require 0 < min-hz < max-hz < 25")
    rows = []

    def keep(row):
        if options.start_us <= row[0] < options.end_us:
            rows.append(row)
    try:
        report = read_recording(options.recording, on_sample=keep)
        output = {
            "provenance": "signal-derived periodicity, biological cadence reference unavailable in this tool",
            "raw_sha256": report["raw_sha256"], "status": report["status"],
            "start_us": options.start_us, "end_us": options.end_us,
            **estimate(rows, report["target_hz"], report["gyro_lsb_per_deg_s"], options.min_hz, options.max_hz),
        }
        with new_output(options.output, encoding="utf-8") as file:
            json.dump(output, file, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"periodicity: {error}\n")


if __name__ == "__main__":
    main()
