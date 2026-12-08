"""Generate a labeled artificial freestyle session for testing Swim Review."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.stroke_demo import crc, frame
from tools.session_io import DONE, HEADER, SAMPLE
from swim_review.recording import Segment, load_recording, save_review
from swim_review import coach, strokes

HZ = 100


def generate(folder, lengths=10, pool_m=25, height_m=1.65, cycles=12, seed=42):
    if lengths < 1 or cycles < 1 or pool_m <= 0 or height_m <= 0:
        raise ValueError("Use positive lengths, cycles, pool distance and height.")
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    angles, acceleration, marks = [], [], []
    elapsed = 0
    number = 0

    def append(euler, accel):
        nonlocal elapsed
        angles.extend(euler)
        acceleration.extend(accel)
        elapsed += len(euler)

    def stamp(sample):
        return 1_000_000 + sample * 10_000

    append(np.zeros((400, 3)), np.zeros((400, 3)))
    lengths_summary = []
    for length in range(lengths):
        begin = elapsed
        heading = (length % 2) * np.pi
        for cycle in range(cycles):
            number += 1
            n = round(HZ * (1.95 + .025 * length + rng.normal(0, .055)))
            u = np.arange(n) / n
            phase = 2 * np.pi * u
            bend = 1 - np.cos(phase)
            amplitude = np.deg2rad(23 + .45 * length + rng.normal(0, .7))
            euler = np.column_stack((amplitude * bend,
                                    np.deg2rad(7) * np.sin(phase) ** 3,
                                    heading + np.deg2rad(9) * np.sin(phase) ** 3))
            omega = 2 * np.pi * HZ / n
            # Prescribed local wrist translation returns to the same point every cycle.
            local_accel = np.column_stack((.12 * omega**2 * np.cos(phase),
                                           -.04 * omega**2 * np.cos(phase),
                                           .06 * omega**2 * np.cos(phase)))
            local_accel[:, :2] *= (-1 if length % 2 else 1)
            start = elapsed
            append(euler, local_accel)
            label = f"L{length+1:02}-stroke-{cycle+1:02}"
            marks.append(Segment(stamp(start), stamp(elapsed), "FREESTYLE", "planned_timing", label, "stroke"))
            # Equal thirds are programmed review intervals with no anatomical phase claim.
            for part in range(3):
                a = start + part * n // 3
                b = start + (part + 1) * n // 3
                marks.append(Segment(stamp(a), stamp(b), "FREESTYLE", "planned_timing",
                                     f"{label}-part-{part+1}", "phase"))
        marks.append(Segment(stamp(begin), stamp(elapsed), "FREESTYLE", "planned_timing",
                             f"length-{length+1:02}", "length"))
        lengths_summary.append(dict(length=length+1, distance_m=pool_m, wrist_cycles=cycles,
                                    duration_s=(elapsed-begin)/HZ))
        if length + 1 < lengths:
            start = elapsed
            u = np.arange(200)/200
            euler = np.zeros((200, 3))
            target = ((length+1) % 2) * np.pi
            euler[:, 2] = heading + (target-heading) * (3*u**2-2*u**3)
            append(euler, np.zeros((200, 3)))
            marks.append(Segment(stamp(start), stamp(elapsed), "TURN", "planned_timing",
                                 f"turn-{length+1:02}", "other"))
    append(np.tile([0, 0, heading], (400, 1)), np.zeros((400, 3)))
    rotations = Rotation.from_euler("xyz", np.asarray(angles))
    gravity = np.array([0., 0., 9.80665])
    accel_g = rotations.inv().apply(np.asarray(acceleration) + gravity) / 9.80665
    gyro = np.zeros_like(accel_g)
    gyro[:-1] = np.rad2deg((rotations[:-1].inv() * rotations[1:]).as_rotvec()) * HZ
    accel_g += rng.normal(0, .002, accel_g.shape)
    gyro += rng.normal(0, .12, gyro.shape)
    raw = np.rint(np.column_stack((accel_g*4096, gyro*32.8)))
    if np.max(np.abs(raw)) >= 32113:
        raise ValueError("Generated motion exceeds the supported sensor range.")
    raw = raw.astype(int)
    path = folder / f"SYNTHETIC_FREESTYLE_{lengths}_LENGTHS.BIN"
    header = HEADER.pack(b"SWIMIMU1", 1, HEADER.size, 900040, HZ, 200, 8, 1000,
                         4096, 328, 0x68, 0x68, 3, 0, b"SYNTHETIC_ONLY", 0, 0)[:-4]
    with path.open("xb") as stream:
        stream.write(header + crc(header))
        for i in range(0, len(raw), 40):
            chunk = raw[i:i+40]
            payload = b"".join(SAMPLE.pack(stamp(i+j), i+j, *map(int, r)) for j, r in enumerate(chunk))
            stream.write(frame(b"DATA", len(chunk), payload))
        n = len(raw)
        stream.write(frame(b"DONE", 0, DONE.pack(n, 0, 0, 0, 0, n, 0, 0, stamp(n))))
    rec = load_recording(path)
    save_review(path.with_suffix(".marks.json"), rec, sorted(marks, key=lambda s:s.start_us), pool_m)
    scenario = dict(origin="synthetic", height_m=height_m, height_use="scenario metadata only",
                    style="freestyle", pool_m=pool_m, lengths=lengths, nominal_distance_m=lengths*pool_m,
                    wrist="left", assumed_cycles_per_length=cycles,
                    approximate_both_arm_strokes_per_length=2*cycles, seed=seed, hz=HZ,
                    sample_count=n, duration_s=n/HZ, raw_sha256=rec.report["raw_sha256"],
                    phase_definition="Programmed equal thirds of each cycle, without anatomical labels",
                    motion="Prescribed multi-axis orientation and local translation with seeded sensor noise",
                    programmed_changes="Gradually longer cycle durations and larger rotation amplitudes",
                    measured_swimmer_samples=0, lengths_summary=lengths_summary)
    path.with_suffix(".scenario.json").write_text(json.dumps(scenario, indent=2)+"\n")
    coach.export(path.with_suffix(".coach.txt"), rec, marks)
    strokes.export_feedback(path.with_suffix(".feedback.csv"), rec, marks, pool_m)
    print(json.dumps({k: scenario[k] for k in ("lengths","nominal_distance_m","assumed_cycles_per_length","duration_s","sample_count")}))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_folder", type=Path)
    parser.add_argument("--lengths", type=int, default=10)
    parser.add_argument("--pool-m", type=float, default=25)
    parser.add_argument("--height-m", type=float, default=1.65)
    parser.add_argument("--cycles", type=int, default=12, help="Complete left-wrist cycles per length.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.new_folder, args.lengths, args.pool_m, args.height_m, args.cycles, args.seed)
