"""Per-drone position/velocity estimation from delayed, noisy, occasionally wrong measurements.

Each axis is an independent constant-velocity Kalman filter. Camera frames
update x,y; the altitude sensor updates z. Measurements are:
  * rejected as 'invalid' if NaN or outside the arena (+ margin),
  * rejected as 'stale' if older than the newest one already used (out-of-order),
  * latency-compensated (pushed forward by velocity x age),
  * gated against the prediction ('outlier'); several consecutive rejections
    re-initialise the filter (it may really have jumped).
"""
import math
from typing import Optional

import numpy as np

from .config import EstimatorConfig, ArenaConfig
from .interfaces import Measurement


class AxisKF:
    def __init__(self, q_acc: float, r: float, cfg: EstimatorConfig):
        self.q, self.r, self.cfg = q_acc, r, cfg
        self.x = np.zeros(2)
        self.P = np.diag([1.0, 1.0])
        self.t: Optional[float] = None
        self.last_stamp = -math.inf
        self.last_update_t = -math.inf  # controller time when an update was accepted
        self.rejects = 0

    @property
    def initialised(self) -> bool:
        return self.t is not None

    def init(self, t: float, z: float, stamp: float):
        self.x = np.array([z, 0.0])
        self.P = np.diag([self.r, 1.0])
        self.t = t
        self.last_stamp = stamp
        self.last_update_t = t
        self.rejects = 0

    def predict(self, t: float):
        if self.t is None:
            return
        dt = t - self.t
        if dt <= 0.0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, t: float, z: float, stamp: float) -> str:
        """Returns 'ok', 'stale' or 'outlier' (called after predict(t))."""
        if stamp <= self.last_stamp:
            return "stale"
        # Latency handling: a reading captured `age` seconds ago measured the state THEN,
        # i.e. z = p(now) - v*age. Expressing that as H=[1,-age] is a proper linear update
        # (no feedback of the velocity estimate into the measurement, which would be unstable).
        age = max(0.0, t - stamp)
        H = np.array([1.0, -age])
        PHt = self.P @ H
        S = float(H @ PHt) + self.r
        innov = z - float(H @ self.x)
        gate = max(self.cfg.gate_sigma * math.sqrt(S), self.cfg.gate_min)
        if abs(innov) > gate:
            self.rejects += 1
            if self.rejects >= self.cfg.reinit_after_rejects:
                self.init(t, z + self.x[1] * age, stamp)
                return "ok"
            return "outlier"
        K = PHt / S
        self.x = self.x + K * innov
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.last_stamp = stamp
        self.last_update_t = t
        self.rejects = 0
        return "ok"


class DroneEstimator:
    def __init__(self, drone_id: int, cfg: EstimatorConfig, arena: ArenaConfig):
        self.id = drone_id
        self.cfg, self.arena = cfg, arena
        self.kx = AxisKF(cfg.q_acc_xy, cfg.r_cam**2, cfg)
        self.ky = AxisKF(cfg.q_acc_xy, cfg.r_cam**2, cfg)
        self.kz = AxisKF(cfg.q_acc_z, cfg.r_baro**2, cfg)

    # ------------------------------------------------------------------ input
    def ingest(self, m: Measurement, t_now: float) -> str:
        """Process one measurement. Returns 'ok' | 'invalid' | 'stale' | 'outlier'."""
        a, mg = self.arena, self.cfg.arena_margin
        if m.kind == "camera":
            if not (math.isfinite(m.x) and math.isfinite(m.y)):
                return "invalid"
            if not (a.x_min - mg <= m.x <= a.x_max + mg and a.y_min - mg <= m.y <= a.y_max + mg):
                return "invalid"
            if not self.kx.initialised:
                self.kx.init(t_now, m.x, m.stamp)
                self.ky.init(t_now, m.y, m.stamp)
                return "ok"
            self.kx.predict(t_now)
            self.ky.predict(t_now)
            sx = self.kx.update(t_now, m.x, m.stamp)
            sy = self.ky.update(t_now, m.y, m.stamp)
            if sx == "ok" and sy == "ok":
                return "ok"
            return "stale" if "stale" in (sx, sy) else "outlier"
        if m.kind == "baro":
            if not math.isfinite(m.z) or not (-0.5 <= m.z <= a.z_max + mg):
                return "invalid"
            if not self.kz.initialised:
                self.kz.init(t_now, m.z, m.stamp)
                return "ok"
            self.kz.predict(t_now)
            return self.kz.update(t_now, m.z, m.stamp)
        return "invalid"

    def predict(self, t: float):
        for k in (self.kx, self.ky, self.kz):
            k.predict(t)

    # ----------------------------------------------------------------- output
    @property
    def ready(self) -> bool:
        return self.kx.initialised and self.kz.initialised

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.kx.x[0], self.ky.x[0], self.kz.x[0]])

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.kx.x[1], self.ky.x[1], self.kz.x[1]])

    def age_xy(self, t: float) -> float:
        """Seconds since the camera last gave an accepted position (inf if never)."""
        return t - self.kx.last_update_t

    def age_z(self, t: float) -> float:
        return t - self.kz.last_update_t
