"""Pluto-like simulator.

Layer 0 (the plan) lives in trajectory.py. This file is "Layer 1": a drone model
that reacts to RC-stick commands the way a real nano-quad does, plus imperfect
sensors. It is NOT a validated model of the Pluto - tune it on real flights
(see README, "Calibrating the simulator").

Modelled imperfections (all configurable in SimConfig):
  * radio/Wi-Fi command latency and optional packet loss
  * attitude response lag, aerodynamic drag, finite tilt
  * constant per-drone push (motor mismatch / bad trim) + OU gusts
  * altitude-hold climb-rate bias
  * camera: Gaussian noise, dropped frames, outliers, latency + jitter, blackouts
  * altitude sensor: noise, bias, latency
  * operator placement error on the ground
"""
import math
from collections import deque
from typing import Dict, List, Tuple

import numpy as np

from .config import SwarmConfig
from .interfaces import DroneInterface, Measurement, PositionSource


class SimDrone:
    def __init__(self, drone_id: int, pos0, cfg: SwarmConfig, rng: np.random.Generator):
        s = cfg.sim
        self.id = drone_id
        self.s = s
        self.ctl = cfg.control
        self.rng = rng
        self.pos = np.array(pos0, dtype=float)
        self.vel = np.zeros(3)
        self.tilt = np.zeros(2)  # [pitch (-> +x accel), roll (-> +y accel)] radians
        self.gust = np.zeros(3)
        self.bias_acc = np.array(
            [rng.normal(0, s.wind_bias_sigma), rng.normal(0, s.wind_bias_sigma), 0.0]
        )
        self.bias_climb = rng.normal(0, s.climb_bias_sigma)
        self.extra_acc = np.zeros(3)  # fault injection: sustained push (m/s^2)
        self.armed = False
        self.landing = False
        self.auto_takeoff = False
        self.killed = False
        self.cmd = (1500, 1500, 1500, 1000)
        self.queue: deque = deque()

    def step(self, t: float, dt: float):
        s, c = self.s, self.ctl
        while self.queue and self.queue[0][0] <= t:
            self.cmd = self.queue.popleft()[1]
        g = s.gravity
        if self.killed:
            if self.pos[2] > 0.0:
                self.vel[2] -= g * dt
                self.pos += self.vel * dt
                if self.pos[2] <= 0.0:
                    self.pos[2], self.vel[:] = 0.0, 0.0
            return
        if not self.armed:
            return

        roll, pitch, _yaw, thr = self.cmd
        max_tilt = math.radians(c.max_tilt_deg)
        if self.landing:
            tilt_d = np.zeros(2)
            vz_cmd = -s.land_rate
        else:
            tilt_d = np.array(
                [
                    c.pitch_sign * (pitch - 1500) / 500.0 * max_tilt,
                    c.roll_sign * (roll - 1500) / 500.0 * max_tilt,
                ]
            )
            tilt_d = np.clip(tilt_d, -max_tilt, max_tilt)
            vz_cmd = np.clip((thr - 1500) / 500.0, -1.0, 1.0) * c.max_climb

        if self.auto_takeoff and not self.landing:
            tilt_d = np.zeros(2)
            vz_cmd = float(np.clip((s.auto_takeoff_height - self.pos[2]) * 2.0, 0.0, 0.5))
            if self.pos[2] >= s.auto_takeoff_height - 0.03:
                self.auto_takeoff = False  # hand over to the sticks (hover)
        self.tilt += (tilt_d - self.tilt) * dt / s.tilt_tau
        # Ornstein-Uhlenbeck gust
        self.gust += (
            -self.gust / s.gust_tau * dt
            + s.gust_sigma * math.sqrt(2.0 / s.gust_tau) * math.sqrt(dt) * self.rng.standard_normal(3)
        )
        a_xy = g * np.tan(self.tilt) - s.drag * self.vel[:2] + self.bias_acc[:2] + self.gust[:2]
        a_xy = a_xy + self.extra_acc[:2]
        self.vel[:2] += a_xy * dt
        vz_target = vz_cmd + self.bias_climb + 0.3 * self.gust[2]
        self.vel[2] += (vz_target - self.vel[2]) * dt / s.climb_tau
        on_ground = self.pos[2] <= 1e-6
        if on_ground and vz_cmd <= 0.02:
            self.vel[:] = 0.0  # sitting on the floor: nothing moves
        self.pos += self.vel * dt
        if self.pos[2] <= 0.0:
            self.pos[2] = 0.0
            if self.vel[2] < 0.0:
                self.vel[2] = 0.0
        if self.landing and self.pos[2] <= 0.0:
            self.armed = False
            self.landing = False


class SimWorld:
    """Owns the simulated drones and sensors. Advance with advance_to(t)."""

    def __init__(self, cfg: SwarmConfig, start_xy: np.ndarray, seed: int = None):
        self.cfg = cfg
        s = cfg.sim
        self.rng = np.random.default_rng(s.seed if seed is None else seed)
        n = cfg.n_drones
        self.t = 0.0
        self.phys_dt = 1.0 / s.physics_hz
        self.drones: Dict[int, SimDrone] = {}
        for i in range(n):
            p0 = np.array(
                [
                    start_xy[i, 0] + self.rng.normal(0, s.init_pos_sigma),
                    start_xy[i, 1] + self.rng.normal(0, s.init_pos_sigma),
                    0.0,
                ]
            )
            self.drones[cfg.drones[i].id] = SimDrone(cfg.drones[i].id, p0, cfg, self.rng)
        self.baro_bias = {i: self.rng.normal(0, s.baro_bias_sigma) for i in self.drones}
        self._next_cam = 0.0
        self._next_baro = 0.0
        self._pending: List[Tuple[float, Measurement]] = []
        self.camera_blackouts: List[Tuple[int, float, float]] = []  # (drone_id or -1, t0, t1)
        self.comm_blackouts: List[Tuple[int, float, float]] = []

    # ------------------------------------------------------------ fault hooks
    def add_camera_blackout(self, drone_id: int, t0: float, t1: float):
        self.camera_blackouts.append((drone_id, t0, t1))

    def add_comm_blackout(self, drone_id: int, t0: float, t1: float):
        self.comm_blackouts.append((drone_id, t0, t1))

    def _in_window(self, windows, drone_id, t):
        return any((d in (-1, drone_id)) and a <= t < b for d, a, b in windows)

    def comm_down(self, drone_id: int) -> bool:
        return self._in_window(self.comm_blackouts, drone_id, self.t)

    # ----------------------------------------------------------------- stepping
    def advance_to(self, t_target: float):
        s = self.cfg.sim
        while self.t < t_target - 1e-12:
            dt = min(self.phys_dt, t_target - self.t)
            self.t += dt
            for d in self.drones.values():
                d.step(self.t, dt)
            self._sense()

    def _sense(self):
        s = self.cfg.sim
        if self.t >= self._next_cam:
            self._next_cam += 1.0 / s.camera_hz
            for i, d in self.drones.items():
                if self._in_window(self.camera_blackouts, i, self.t):
                    continue
                if self.rng.random() < s.cam_dropout:
                    continue
                xy = d.pos[:2] + self.rng.normal(0, s.cam_sigma, 2)
                if self.rng.random() < s.cam_outlier_prob:
                    ang = self.rng.uniform(0, 2 * math.pi)
                    xy = xy + self.rng.uniform(0.2, 0.5) * np.array([math.cos(ang), math.sin(ang)])
                deliver = self.t + s.cam_latency + self.rng.uniform(0, s.cam_jitter)
                self._pending.append(
                    (deliver, Measurement(i, self.t, x=float(xy[0]), y=float(xy[1]), kind="camera"))
                )
        if self.t >= self._next_baro:
            self._next_baro += 1.0 / s.baro_hz
            for i, d in self.drones.items():
                z = d.pos[2] + self.baro_bias[i] + self.rng.normal(0, s.baro_sigma)
                self._pending.append(
                    (self.t + s.baro_latency, Measurement(i, self.t, z=float(z), kind="baro"))
                )

    def truth(self) -> np.ndarray:
        """(N,3) true positions, ordered by drone id (SIMULATION ONLY - for metrics)."""
        return np.array([self.drones[i].pos.copy() for i in sorted(self.drones)])

    def truth_vel(self) -> np.ndarray:
        return np.array([self.drones[i].vel.copy() for i in sorted(self.drones)])


class SimDroneLink(DroneInterface):
    def __init__(self, world: SimWorld, drone_id: int):
        self.world = world
        self.drone_id = drone_id
        self.drone = world.drones[drone_id]
        self.connected = False

    def connect(self):
        self.connected = True

    def _check(self):
        if not self.connected:
            raise ConnectionError("not connected")
        if self.world.comm_down(self.drone_id):
            raise ConnectionError(f"drone {self.drone_id}: link down")

    def arm(self):
        self._check()
        self.drone.armed = True

    def takeoff(self):
        self._check()
        self.drone.armed = True
        self.drone.auto_takeoff = True

    def send_rc(self, roll, pitch, yaw, throttle):
        self._check()
        s = self.world.cfg.sim
        if s.send_loss_prob and self.world.rng.random() < s.send_loss_prob:
            return  # silently lost packet
        self.drone.queue.append((self.world.t + s.cmd_latency, (roll, pitch, yaw, throttle)))

    def land(self):
        self._check()
        self.drone.landing = True

    def disarm(self):
        self._check()
        self.drone.armed = False

    def emergency_stop(self):
        # Works even if the link is "down" in the sim (a hard kill is out-of-band).
        self.drone.killed = True
        self.drone.armed = False


class SimPositionSource(PositionSource):
    def __init__(self, world: SimWorld):
        self.world = world

    def poll(self, t: float) -> List[Measurement]:
        ready = [m for (td, m) in self.world._pending if td <= t]
        self.world._pending = [(td, m) for (td, m) in self.world._pending if td > t]
        ready.sort(key=lambda m: m.stamp)
        return ready
