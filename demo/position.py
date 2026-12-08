"""Short-horizon position integration for the bench demo."""
from collections import deque
from dataclasses import dataclass

import numpy as np

GRAVITY = 9.80665


@dataclass(frozen=True)
class Displacement:
    elapsed_s: float
    xyz_m: tuple[float, float, float]


class Position:
    """Integrate with a stationary origin; keep drift visible and stop at gaps."""

    def __init__(self, metadata):
        self.metadata = metadata
        self.reset()

    def reset(self):
        self.anchor_us = None
        self.previous = None
        self.baseline = self.last_accel = None
        self.velocity = np.zeros(3)
        self.xyz = np.zeros(3)
        self.broken = False
        self.quiet_since_us = None
        self.still = True

    def update(self, sample, estimate, stationary, gyro_bias=None):
        if estimate is None:
            self.reset()
            return None
        if self.broken:
            return None
        accel_g = np.asarray(sample.accel) / self.metadata.accel_lsb_per_g
        world = estimate.fused.apply(accel_g) * GRAVITY
        if max(map(abs, (*sample.accel, *sample.gyro))) >= 32113:
            self.broken = True
            return None
        if self.previous is None:
            mean_g = np.mean([row[1] for row in stationary], axis=0)
            self.baseline = estimate.fused.apply(mean_g) * GRAVITY
            self.anchor_us = sample.t_us
        linear = world - self.baseline
        if gyro_bias is not None:
            rate = np.asarray(sample.gyro) * (10 / self.metadata.gyro_lsb_per_dps_x10) - gyro_bias
            if np.linalg.norm(linear) < .25 and np.linalg.norm(rate) < 2:
                if self.quiet_since_us is None:
                    self.quiet_since_us = sample.t_us
                self.still |= sample.t_us - self.quiet_since_us >= 250_000
            else:
                self.quiet_since_us = None
                self.still = False
            if self.still:
                self.velocity.fill(0)
                linear = np.zeros(3)
        if self.previous is not None:
            delta_us = sample.t_us - self.previous.t_us
            if sample.index != self.previous.index + 1 or not 0 < delta_us <= 1_500_000 / self.metadata.hz:
                self.broken = True
                return None
            if gyro_bias is None or not self.still:
                dt = delta_us * 1e-6
                velocity = self.velocity + (self.last_accel + linear) * (.5 * dt)
                self.xyz += (self.velocity + velocity) * (.5 * dt)
                self.velocity = velocity
        self.previous = sample
        self.last_accel = linear
        return Displacement((sample.t_us - self.anchor_us) * 1e-6, tuple(map(float, self.xyz)))


class AccelOnlyPosition:
    """Double-integrate accelerometer counts in the initial board frame.

    Rotation is deliberately unobserved: a tilt can appear as false movement.
    This is a teaching trace, not an absolute position estimate.
    """

    def __init__(self, metadata):
        self.metadata = metadata
        self.reset()

    def reset(self):
        self.previous = None
        self.stationary = deque(maxlen=round(2 * self.metadata.hz) + 1)
        self.baseline = None
        self.anchor_us = None
        self.last_accel = None
        self.velocity = np.zeros(3)
        self.xyz = np.zeros(3)
        self.broken = False
        self.message = "Hold the board still for 2 seconds"

    def update(self, sample):
        previous = self.previous
        if previous and sample.t_us < previous.t_us and sample.index < previous.index:
            self.reset()
            previous = None
        elif previous and (sample.t_us <= previous.t_us or sample.index <= previous.index):
            return None
        if previous:
            dt_us = sample.t_us - previous.t_us
            if sample.index != previous.index + 1 or dt_us > 1_500_000 / self.metadata.hz:
                self.broken = True
                self.message = "Sample gap. Press R while still to re-zero."
                return None
        if self.broken:
            return None
        if any(abs(value) >= 32113 for value in sample.accel):
            self.broken = True
            self.message = "Accelerometer clipping. Press R while still to re-zero."
            return None
        accel_g = np.asarray(sample.accel, dtype=float) / self.metadata.accel_lsb_per_g
        self.previous = sample
        if self.baseline is None:
            if abs(np.linalg.norm(accel_g) - 1) > .15:
                self.stationary.clear()
                self.message = "Motion detected. Hold the board still for 2 seconds."
                return None
            self.stationary.append((sample.t_us, accel_g))
            if sample.t_us - self.stationary[0][0] < 1_000_000 * (2 - 1 / self.metadata.hz):
                return None
            vectors = np.array([row[1] for row in self.stationary])
            if np.max(np.std(vectors, axis=0)) > .025:
                self.message = "Board moved during calibration. Hold it still."
                return None
            self.baseline = np.mean(vectors, axis=0) * GRAVITY
            self.anchor_us = sample.t_us
            self.last_accel = np.zeros(3)
            self.message = "Tracking in initial board axes; tilt causes false movement"
            return Displacement(0.0, (0.0, 0.0, 0.0))
        dt = (sample.t_us - previous.t_us) * 1e-6
        linear = accel_g * GRAVITY - self.baseline
        velocity = self.velocity + (self.last_accel + linear) * (.5 * dt)
        self.xyz += (self.velocity + velocity) * (.5 * dt)
        self.velocity = velocity
        self.last_accel = linear
        return Displacement((sample.t_us - self.anchor_us) * 1e-6,
                            tuple(map(float, self.xyz)))
