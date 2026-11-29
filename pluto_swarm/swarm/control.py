"""Closed-loop position control for one drone, outputting RC stick values.

Cascade:
    position error --(Kp)--> desired velocity (+ trajectory feed-forward)
    velocity error --(PI)--> desired acceleration --> tilt --> pitch/roll stick
    altitude: desired climb rate (+ integral for altitude-hold bias) --> throttle stick

Yaw is held at centre; the world frame is assumed aligned with the drone body
(x forward / y right). The stick<->tilt/climb mapping is an ASSUMPTION that has
to be identified on the real drone (see README, "Calibrating").
"""
import math
from typing import Dict, Tuple

import numpy as np

from .config import ControlConfig

G = 9.81


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


class DroneController:
    def __init__(self, cfg: ControlConfig, closed_loop: bool = True):
        self.c = cfg
        self.closed_loop = closed_loop
        self.reset()

    def reset(self):
        self.i_v = np.zeros(2)  # integral of velocity error (xy)
        self.i_z = 0.0  # integral of altitude error

    # ------------------------------------------------------------------ mapping
    def _rc(self, offset_norm: float) -> int:
        return int(round(_clip(1500 + 500 * offset_norm, self.c.rc_min, self.c.rc_max)))

    def neutral(self) -> Tuple[int, int, int, int]:
        """Centred sticks: relies on the drone's own stabilisation/altitude hold."""
        return (1500, 1500, 1500, 1500)

    # ------------------------------------------------------------------ control
    def compute(self, ref_pos, ref_vel, est_pos, est_vel, dt: float):
        """Returns ((roll, pitch, yaw, throttle), debug dict)."""
        c = self.c
        max_tilt = math.radians(c.max_tilt_deg)

        if not self.closed_loop:
            # Feed-forward only: what a drone does if nobody corrects it (drift demo).
            a_xy = c.nominal_drag * np.asarray(ref_vel[:2])
            vz_cmd = ref_vel[2]
            tilt = np.clip(a_xy / G, -max_tilt, max_tilt)
            roll = self._rc(c.roll_sign * tilt[1] / max_tilt)
            pitch = self._rc(c.pitch_sign * tilt[0] / max_tilt)
            thr = self._rc(vz_cmd / c.max_climb)
            return (roll, pitch, 1500, thr), {"mode": "open_loop"}

        e_xy = np.asarray(ref_pos[:2]) - np.asarray(est_pos[:2])
        v_des = np.asarray(ref_vel[:2]) + c.kp_xy * e_xy
        n = np.linalg.norm(v_des)
        if n > c.v_max_xy:
            v_des = v_des * (c.v_max_xy / n)
        ev = v_des - np.asarray(est_vel[:2])
        a_des = c.kv_xy * ev + self.i_v + c.nominal_drag * v_des
        tilt = a_des / G
        tilt_sat = np.clip(tilt, -max_tilt, max_tilt)
        # anti-windup: integrate only when not saturated on that axis
        for k in range(2):
            if abs(tilt[k]) <= max_tilt:
                self.i_v[k] = _clip(self.i_v[k] + c.ki_xy * ev[k] * dt, -c.int_limit_xy, c.int_limit_xy)
        roll = self._rc(c.roll_sign * tilt_sat[1] / max_tilt)
        pitch = self._rc(c.pitch_sign * tilt_sat[0] / max_tilt)

        e_z = ref_pos[2] - est_pos[2]
        vz_des = _clip(ref_vel[2] + c.kp_z * e_z, -c.v_max_z, c.v_max_z)
        u = vz_des + self.i_z
        thr_norm = u / c.max_climb
        if abs(thr_norm) < 1.0:
            self.i_z = _clip(self.i_z + c.ki_z * e_z * dt, -c.int_limit_z, c.int_limit_z)
        thr = self._rc(_clip(thr_norm, -1.0, 1.0))
        return (roll, pitch, 1500, thr), {
            "e_xy": e_xy,
            "e_z": e_z,
            "v_des": v_des,
            "i_v": self.i_v.copy(),
            "i_z": self.i_z,
        }
