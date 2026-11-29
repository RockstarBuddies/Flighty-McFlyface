"""Synchronised trajectory planning on one shared clock.

The whole swarm follows `SwarmPlan.sample(t)`. Drone i's wave is the same
sinusoid as drone 0's, delayed by i * delay seconds, so synchronisation is a
property of the plan (one clock) and not of separately timed scripts.
"""
import numpy as np

from .config import SwarmConfig
from .formations import formation_xy, wave_directions


def smoothstep5(s):
    """Quintic ease (zero velocity and acceleration at both ends), s clipped to [0,1]."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class SwarmPlan:
    PHASES = ("takeoff", "pre_hold", "wave", "post_hold", "landing", "done")

    def __init__(self, cfg: SwarmConfig):
        self.cfg = cfg
        self.n = cfg.n_drones
        self.xy = formation_xy(cfg)  # (N,2)
        self.dirs = wave_directions(cfg)  # (N,3)
        tm, w = cfg.timing, cfg.wave
        self.z0 = cfg.formation.hover_altitude
        self.z_floor = tm.land_floor
        self.delay = cfg.wave_delay
        self.cycle_len = w.cycles * w.period  # each drone's own oscillation length
        self.t_takeoff_end = tm.takeoff_time
        self.t_wave_start = self.t_takeoff_end + tm.pre_hold
        self.wave_len = self.cycle_len + (self.n - 1) * self.delay
        self.t_wave_end = self.t_wave_start + self.wave_len
        self.t_land_start = self.t_wave_end + tm.post_hold
        self.duration = self.t_land_start + tm.landing_time

    # ------------------------------------------------------------------ phases
    def phase(self, t: float) -> str:
        if t < self.t_takeoff_end:
            return "takeoff"
        if t < self.t_wave_start:
            return "pre_hold"
        if t < self.t_wave_end:
            return "wave"
        if t < self.t_land_start:
            return "post_hold"
        if t < self.duration:
            return "landing"
        return "done"

    @property
    def wave_window(self):
        return (self.t_wave_start, self.t_wave_end)

    # --------------------------------------------------------------- positions
    def base_height(self, t: float) -> float:
        tm = self.cfg.timing
        if t < self.t_land_start:
            return self.z0 * float(smoothstep5(t / tm.takeoff_time))
        s = float(smoothstep5((t - self.t_land_start) / tm.landing_time))
        return self.z0 + (self.z_floor - self.z0) * s

    def wave_offset(self, t: float) -> np.ndarray:
        """(N,) signed wave displacement of every drone at plan time t."""
        w = self.cfg.wave
        s = t - self.t_wave_start - np.arange(self.n) * self.delay
        active = (s >= 0.0) & (s <= self.cycle_len)
        env = smoothstep5(s / w.ramp) * smoothstep5((self.cycle_len - s) / w.ramp)
        off = w.amplitude * env * np.sin(2.0 * np.pi * s / w.period)
        return np.where(active, off, 0.0)

    def positions(self, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, self.duration))
        pos = np.zeros((self.n, 3))
        pos[:, :2] = self.xy
        pos[:, 2] = self.base_height(t)
        pos += self.dirs * self.wave_offset(t)[:, None]
        return pos

    def sample(self, t: float):
        """Return (positions (N,3), velocities (N,3)) at plan time t."""
        h = 1e-3
        p = self.positions(t)
        v = (self.positions(t + h) - self.positions(t - h)) / (2.0 * h)
        if t <= 0.0 or t >= self.duration:
            v = np.zeros_like(v)
        return p, v

    def sample_batch(self, ts):
        """(T,N,3) positions for an array of times (used by validation / metrics)."""
        return np.stack([self.positions(t) for t in ts])
