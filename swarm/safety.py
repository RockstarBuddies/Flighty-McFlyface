"""Safety supervisor.

Modes
-----
NOMINAL : the shared plan clock runs.
HOLD    : the plan clock is PAUSED; every drone holds the paused target. Entered on
          stale localisation, critical separation or a large tracking deviation.
          Resumes automatically once all conditions have been clear for `resume_delay`.
LAND    : latched. Controlled descent (or firmware landing for drones we cannot see).
          Entered on localisation/communication loss, geofence breach, or a hold /
          separation / deviation condition that does not clear in time.
KILL    : latched. Operator emergency stop: motors off.
"""
import math
from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Dict, List, Optional, Set

import numpy as np

from .config import SwarmConfig
from .estimator import DroneEstimator
from .logging_utils import EventLog


class Mode(str, Enum):
    NOMINAL = "NOMINAL"
    HOLD = "HOLD"
    LAND = "LAND"
    KILL = "KILL"


@dataclass
class SafetyDecision:
    mode: Mode
    blind: Set[int] = field(default_factory=set)  # camera data stale -> hover on neutral sticks
    lost: Set[int] = field(default_factory=set)  # unrecoverable -> firmware land
    min_sep: float = math.inf
    max_dev: float = 0.0
    reasons: List[str] = field(default_factory=list)


class SafetyMonitor:
    def __init__(self, cfg: SwarmConfig, events: EventLog):
        self.cfg, self.s, self.ev = cfg, cfg.safety, events
        self.mode = Mode.NOMINAL
        self._hold_since: Optional[float] = None
        self._clear_since: Optional[float] = None
        self._sep_since: Optional[float] = None
        self._dev_since: Optional[float] = None
        self._active: Set[str] = set()  # conditions currently reported (to log once)

    # -- helpers -------------------------------------------------------------
    def _flag(self, t, key, level, msg):
        if key not in self._active:
            self._active.add(key)
            self.ev.add(t, level, "safety", msg)

    def _unflag(self, key):
        self._active.discard(key)

    def _set_mode(self, t, mode: Mode, why: str):
        if mode != self.mode:
            lvl = "INFO" if mode == Mode.NOMINAL else ("WARN" if mode == Mode.HOLD else "ERROR")
            self.ev.add(t, lvl, "safety", f"{self.mode.value} -> {mode.value}: {why}")
            self.mode = mode

    def force_land(self, t: float, why: str):
        """Latch LAND from outside (e.g. takeoff did not complete)."""
        self._set_mode(t, Mode.LAND, why)

    # -- main ----------------------------------------------------------------
    def evaluate(
        self,
        t: float,
        est: Dict[int, DroneEstimator],
        refs: Dict[int, np.ndarray],
        comm_fail: Dict[int, int],
        estop: bool = False,
    ) -> SafetyDecision:
        s, a = self.s, self.cfg.arena
        dec = SafetyDecision(mode=self.mode)

        if estop:
            self._set_mode(t, Mode.KILL, "operator emergency stop")
        if self.mode == Mode.KILL:
            dec.mode = self.mode
            return dec

        # --- per-drone data freshness / link health
        for i, e in est.items():
            age = e.age_xy(t)
            if age > s.loss_timeout or comm_fail.get(i, 0) >= s.comm_fail_limit:
                dec.lost.add(i)
            elif age > s.stale_hold or e.age_z(t) > 2 * s.stale_hold:
                dec.blind.add(i)
        for i in dec.lost:
            self._flag(t, f"lost{i}", "ERROR", f"drone {i}: localisation/communication lost")
        for i in list(est):
            if i not in dec.lost:
                self._unflag(f"lost{i}")
        for i in dec.blind:
            self._flag(t, f"blind{i}", "WARN", f"drone {i}: position data stale ({est[i].age_xy(t):.2f}s)")
        for i in list(est):
            if i not in dec.blind:
                self._unflag(f"blind{i}")

        visible = [i for i in est if i not in dec.lost and i not in dec.blind]
        pos = {i: est[i].pos for i in visible}

        # --- geofence (hard): estimated position outside the arena
        fence = False
        for i, p in pos.items():
            if not (a.x_min <= p[0] <= a.x_max and a.y_min <= p[1] <= a.y_max) or p[2] > a.z_max:
                fence = True
                self._flag(t, f"fence{i}", "ERROR", f"drone {i} breached geofence at ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})")
            else:
                self._unflag(f"fence{i}")

        # --- separation (3D, estimated)
        min_sep = math.inf
        for i, j in combinations(visible, 2):
            min_sep = min(min_sep, float(np.linalg.norm(pos[i] - pos[j])))
        dec.min_sep = min_sep
        sep_crit = min_sep < s.sep_crit
        if sep_crit:
            self._flag(t, "sepcrit", "ERROR", f"separation critical: {min_sep:.2f} m")
            self._sep_since = self._sep_since if self._sep_since is not None else t
        else:
            self._unflag("sepcrit")
            self._sep_since = None
        if min_sep < s.sep_warn:
            self._flag(t, "sepwarn", "WARN", f"separation low: {min_sep:.2f} m")
        else:
            self._unflag("sepwarn")

        # --- tracking deviation
        max_dev = 0.0
        for i in visible:
            if i in refs:
                max_dev = max(max_dev, float(np.linalg.norm(pos[i] - refs[i])))
        dec.max_dev = max_dev
        if max_dev > s.dev_warn:
            self._flag(t, "devwarn", "WARN", f"tracking deviation {max_dev:.2f} m")
        else:
            self._unflag("devwarn")
        dev_big = max_dev > s.dev_hold
        if max_dev > s.dev_land:
            self._dev_since = self._dev_since if self._dev_since is not None else t
        else:
            self._dev_since = None

        # --- decisions ---------------------------------------------------------------
        if self.mode == Mode.LAND:
            dec.mode = Mode.LAND
            return dec

        why = None
        if dec.lost:
            why = f"drone(s) {sorted(dec.lost)} lost"
        elif fence:
            why = "geofence breach"
        elif self._sep_since is not None and t - self._sep_since > s.sep_land_after:
            why = f"separation below {s.sep_crit} m for > {s.sep_land_after}s"
        elif self._dev_since is not None and t - self._dev_since > s.dev_land_after:
            why = f"deviation above {s.dev_land} m for > {s.dev_land_after}s"
        elif self._hold_since is not None and t - self._hold_since > s.hold_land_after:
            why = f"HOLD not cleared within {s.hold_land_after}s"
        if why:
            self._set_mode(t, Mode.LAND, why)
            dec.mode = Mode.LAND
            dec.reasons.append(why)
            return dec

        hold_needed = bool(dec.blind) or sep_crit or dev_big
        if hold_needed:
            self._clear_since = None
            if self.mode != Mode.HOLD:
                self._hold_since = t
                reason = "stale data" if dec.blind else ("critical separation" if sep_crit else "large deviation")
                self._set_mode(t, Mode.HOLD, reason)
        elif self.mode == Mode.HOLD:
            self._clear_since = self._clear_since if self._clear_since is not None else t
            if t - self._clear_since >= s.resume_delay:
                self._set_mode(t, Mode.NOMINAL, "conditions clear, resuming plan")
                self._hold_since = None
                self._clear_since = None
        dec.mode = self.mode
        return dec
