"""Deterministic synthetic lesson. Values are generated, including residual gyro bias."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from demo.telemetry import Metadata, Sample

METADATA = Metadata(hz=50, accel_lsb_per_g=4096, gyro_lsb_per_dps_x10=328)
DURATION_S = 23
PHASES = (
    (3, "Hold still and calibrate"),
    (6, "Slow tilt"),
    (8, "Hold tilted"),
    (10, "Return to level"),
    (12, "Quick level slide"),
    (17, "Hold level and watch gyro drift"),
    (20, "Flat yaw turn"),
    (DURATION_S, "Hold heading"),
)


def eased(value):
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def frames():
    hz = METADATA.hz
    previous = Rotation.identity()
    for index in range(DURATION_S * hz):
        t = index / hz
        roll = 45 * (eased((t - 3) / 3) - eased((t - 8) / 2))
        yaw = 90 * eased((t - 17) / 3)
        pose = Rotation.from_euler("xyz", [roll, 0, yaw], degrees=True)
        slide_g = 0.95 * math.sin(math.tau * (t - 10) / 2) if 10 <= t < 12 else 0.0
        accel = pose.inv().apply([slide_g, 0.0, 1.0])
        gyro = np.degrees((previous.inv() * pose).as_rotvec()) * hz
        gyro += [0.18, 0.0, 0.05]
        if t >= 3:
            gyro += [1.5, 0.0, 0.6]
        previous = pose
        raw_accel = tuple(round(v * METADATA.accel_lsb_per_g) for v in accel)
        raw_gyro = tuple(round(v * METADATA.gyro_lsb_per_dps_x10 / 10) for v in gyro)
        phase = next(label for end, label in PHASES if t < end)
        yield Sample(round(t * 1_000_000), index, raw_accel, raw_gyro), phase
