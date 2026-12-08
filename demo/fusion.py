"""Three estimators sharing the same samples and stationary start pose."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

WORLD_UP = np.array([0.0, 0.0, 1.0])
CORRECTION_GAIN = 2.0
GRAVITY_MARGIN_G = 0.15
MAX_DT_US = 100_000
CALIBRATION_SECONDS = 2.0
CALIBRATION_RATE_LIMIT_DPS = 15.0


def tilt_from_accel(accel):
    """Return a body-to-world rotation with zero reference yaw."""
    x, y, z = accel
    roll = math.atan2(y, z)
    pitch = math.atan2(-x, math.hypot(y, z))
    return Rotation.from_euler("xyz", [roll, pitch, 0.0])


@dataclass(frozen=True)
class Estimate:
    accelerometer: Rotation
    gyroscope: Rotation
    fused: Rotation
    accel_g: float
    correction_weight: float
    skipped: int
    message: str


class Orientation:
    def __init__(self, metadata):
        self.metadata = metadata
        self.rezero()

    def rezero(self):
        self.previous = None
        self.stationary = deque(maxlen=math.ceil(CALIBRATION_SECONDS * self.metadata.hz) + 1)
        self.gyro_bias = None
        self.estimate = None
        self.skipped = 0
        self.message = "Hold the board still for 2 seconds"

    def seed(self, gravity_g, gyro_bias_dps):
        """Start from a separately recorded stationary reference."""
        self.rezero()
        gravity = np.asarray(gravity_g, dtype=float)
        self.gyro_bias = np.asarray(gyro_bias_dps, dtype=float)
        self.stationary.append((0, gravity, self.gyro_bias))
        pose = tilt_from_accel(gravity)
        self.message = "Tracking"
        self.estimate = Estimate(pose, pose, pose, np.linalg.norm(gravity), 0., 0, self.message)

    def push(self, sample):
        previous = self.previous
        if previous and sample.index < previous.index and sample.t_us < previous.t_us:
            self.rezero()
            previous = None
        if previous and (sample.index <= previous.index or sample.t_us <= previous.t_us):
            return self.estimate

        self.previous = sample
        dt_us = sample.t_us - previous.t_us if previous else 0
        index_step = sample.index - previous.index if previous else 1
        gap = previous is not None and (index_step != 1 or dt_us > 3_000_000 / (2 * self.metadata.hz))
        if dt_us > MAX_DT_US:
            self.rezero()
            self.previous = sample
            self.message = "Long data gap. Hold still to re-zero."
        elif gap:
            self.skipped += max(1, index_step - 1)
            self.stationary.clear()

        accel = np.array(sample.accel) / self.metadata.accel_lsb_per_g
        gyro_dps = np.array(sample.gyro) * 10 / self.metadata.gyro_lsb_per_dps_x10
        magnitude = float(np.linalg.norm(accel))
        weight = max(0.0, 1.0 - abs(magnitude - 1.0) / GRAVITY_MARGIN_G)

        if self.gyro_bias is None:
            if weight == 0 or np.linalg.norm(gyro_dps) > CALIBRATION_RATE_LIMIT_DPS:
                self.stationary.clear()
                self.message = "Motion detected. Hold the board still for 2 seconds."
                return None
            self.stationary.append((sample.t_us, accel, gyro_dps))
            span_us = sample.t_us - self.stationary[0][0]
            # Tolerate one nominal USB frame of device-clock jitter at the boundary.
            if span_us < 1_000_000 * (CALIBRATION_SECONDS - 1 / self.metadata.hz):
                return None
            gravity_samples = [row[1] for row in self.stationary]
            rates = [row[2] for row in self.stationary]
            if np.max(np.std(gravity_samples, axis=0)) > 0.025 or np.max(np.std(rates, axis=0)) > 0.5:
                self.message = "Board moved during calibration. Hold it still."
                return None
            self.gyro_bias = np.mean(rates, axis=0)
            start = tilt_from_accel(np.mean(gravity_samples, axis=0))
            self.message = "Tracking"
            self.estimate = Estimate(start, start, start, magnitude, weight, self.skipped, self.message)
            return self.estimate

        last = self.estimate
        accel_only = tilt_from_accel(accel) if magnitude >= 0.05 else last.accelerometer
        gyro = last.gyroscope
        fused = last.fused
        self.message = "Missing sample. Held gyro and fused pose for this step." if gap else "Tracking"
        if not gap:
            dt = dt_us * 1e-6
            rate = np.radians(gyro_dps - self.gyro_bias)
            correction = np.zeros(3)
            if weight > 0.0:
                predicted_up = fused.inv().apply(WORLD_UP)
                correction = CORRECTION_GAIN * weight * np.cross(accel / magnitude, predicted_up)
            gyro = gyro * Rotation.from_rotvec(rate * dt)
            fused = fused * Rotation.from_rotvec((rate + correction) * dt)
        self.estimate = Estimate(accel_only, gyro, fused, magnitude, weight, self.skipped, self.message)
        return self.estimate
