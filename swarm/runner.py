"""SwarmController: the control cycle that ties localisation, planning, safety and
drone commands together. Identical for simulation and hardware - only the
`links` (DroneInterface) and `source` (PositionSource) objects differ.

Usage (the caller owns the clock):
    ctl = SwarmController(cfg, plan, links, source)
    report = ctl.preflight()                    # plan checks, raises PreflightError
    while not ctl.localisation_ready(t): ...    # call ctl.prepare(t) each cycle
    ctl.start(t)                                # arms all drones, starts the plan clock
    while not ctl.tick(t): t += dt              # one control cycle
"""
import math
from typing import Callable, Dict, Optional

import numpy as np

from .config import SwarmConfig
from .control import DroneController
from .estimator import DroneEstimator
from .interfaces import DroneInterface, PositionSource
from .logging_utils import EventLog, FlightLog
from .safety import Mode, SafetyDecision, SafetyMonitor
from .trajectory import SwarmPlan
from .validation import PreflightError, ValidationReport, validate_plan


class SwarmController:
    def __init__(
        self,
        cfg: SwarmConfig,
        plan: SwarmPlan,
        links: Dict[int, DroneInterface],
        source: PositionSource,
        closed_loop: bool = True,
        safety_enabled: bool = True,
        truth_fn: Optional[Callable[[], np.ndarray]] = None,
        events: Optional[EventLog] = None,
    ):
        self.cfg, self.plan, self.links, self.source = cfg, plan, links, source
        self.ids = [d.id for d in cfg.drones]
        self.n = len(self.ids)
        self.events = events or EventLog()
        self.est = {i: DroneEstimator(i, cfg.estimator, cfg.arena) for i in self.ids}
        self.ctl = {i: DroneController(cfg.control, closed_loop) for i in self.ids}
        self.safety = SafetyMonitor(cfg, self.events)
        self.safety_enabled = safety_enabled
        self.closed_loop = closed_loop
        self.truth_fn = truth_fn
        self.log = FlightLog(self.n)
        self.meas_stats = {"ok": 0, "invalid": 0, "stale": 0, "outlier": 0}
        self.comm_fail = {i: 0 for i in self.ids}
        self.estop = False
        self.mode = Mode.NOMINAL
        self.started = False
        self.finished = False
        self.plan_t = 0.0
        self.last_t: Optional[float] = None
        self.fw_landing = False
        self.fw_land_t: Optional[float] = None
        self._landed_since: Optional[float] = None
        self._land_requested = set()
        self._land_sent = set()  # drones that already accepted a firmware land() command
        self._land_xy = None
        self._land_z0 = None
        self._land_t0 = None
        self.last_decision = SafetyDecision(mode=Mode.NOMINAL)
        self.last_ref = np.zeros((self.n, 3))
        self.takeoff_wait = False
        self._takeoff_t0: Optional[float] = None
        self._takeoff_ok_since: Optional[float] = None

    # ------------------------------------------------------------ pre-flight
    def preflight(self) -> ValidationReport:
        rep = validate_plan(self.cfg, self.plan)
        self.events.add(0.0, "INFO" if rep.ok else "ERROR", "preflight", str(rep).splitlines()[0])
        for v in rep.violations:
            self.events.add(0.0, "ERROR", "preflight", v)
        if not rep.ok:
            raise PreflightError(str(rep))
        return rep

    def _ingest(self, t: float):
        for m in self.source.poll(t):
            if m.drone_id not in self.est:
                self.events.add(t, "WARN", "localisation", f"measurement for unknown drone id {m.drone_id}")
                continue
            st = self.est[m.drone_id].ingest(m, t)
            self.meas_stats[st] += 1
        for e in self.est.values():
            e.predict(t)

    def prepare(self, t: float):
        """Feed sensors before arming (no commands are sent)."""
        self._ingest(t)

    def localisation_ready(self, t: float) -> bool:
        return all(e.ready and e.age_xy(t) < 0.5 for e in self.est.values())

    def check_drone_identity(self, tol: float = 0.30):
        """Each drone must be seen near its own formation slot before arming; catches
        swapped IPs / marker ids, which would otherwise send commands to the wrong drone."""
        for k, i in enumerate(self.ids):
            p = self.est[i].pos[:2]
            d = float(np.linalg.norm(p - self.plan.xy[k]))
            if d > tol:
                raise PreflightError(
                    f"drone {i} is at ({p[0]:.2f},{p[1]:.2f}) but its slot is "
                    f"({self.plan.xy[k][0]:.2f},{self.plan.xy[k][1]:.2f}) (off by {d:.2f} m): "
                    "check marker id / IP mapping and placement"
                )

    # ---------------------------------------------------------------- start
    def start(self, t: float):
        for i in self.ids:
            self.links[i].arm()
            self.ctl[i].reset()
        self.started = True
        self.last_t = t
        self.last_ref = self.plan.sample(0.0)[0]  # safety compares against the real plan start
        if self.cfg.timing.takeoff_mode == "firmware":
            for i in self.ids:
                self._send(t, i, self.links[i].takeoff)
            self.takeoff_wait = True
            self._takeoff_t0 = t
            self.events.add(t, "INFO", "swarm", f"armed {self.n} drones, firmware takeoff commanded")
        else:
            self.events.add(t, "INFO", "swarm", f"armed {self.n} drones, plan clock started")

    def emergency_stop(self):
        self.estop = True

    # ------------------------------------------------------------- helpers
    def _send(self, t, i, fn, *args) -> bool:
        try:
            fn(*args)
            self.comm_fail[i] = 0
            return True
        except ConnectionError:
            self.comm_fail[i] += 1
            if self.comm_fail[i] == 1:
                self.events.add(t, "WARN", "comms", f"drone {i}: send failed")
            return False

    def _update_takeoff_wait(self, t: float):
        """Firmware takeoff: wait until every drone is airborne and steady, then start the plan
        at its hover phase. Gives up (controlled landing) if that takes too long."""
        tm = self.cfg.timing
        ready = all(
            self.est[i].ready and self.est[i].pos[2] >= tm.takeoff_ready_z and abs(self.est[i].vel[2]) < 0.2
            for i in self.ids
        )
        if ready:
            self._takeoff_ok_since = self._takeoff_ok_since if self._takeoff_ok_since is not None else t
            if t - self._takeoff_ok_since >= tm.takeoff_ready_hold:
                self.takeoff_wait = False
                self.plan_t = self.plan.t_takeoff_end
                for i in self.ids:
                    self.ctl[i].reset()
                self.events.add(t, "INFO", "swarm", "all drones airborne, plan clock started at hover")
        else:
            self._takeoff_ok_since = None
            if t - self._takeoff_t0 > tm.takeoff_wait_max:
                self.safety.force_land(t, f"takeoff not complete after {tm.takeoff_wait_max:.0f}s")

    def _begin_land(self, t, dec: SafetyDecision):
        self.mode = Mode.LAND
        self._land_t0 = t
        self._land_xy = np.array([self.last_ref[k, :2] for k in range(self.n)])
        self._land_z0 = np.array([self.est[i].pos[2] for i in self.ids])
        self.events.add(t, "ERROR", "swarm", f"controlled landing started ({'; '.join(dec.reasons) or 'safety'})")
        for i in dec.lost:  # cannot be controlled: firmware landing right now
            self._land_requested.add(i)

    # ----------------------------------------------------------------- tick
    def tick(self, t: float) -> bool:
        """One control cycle at time t. Returns True when the flight is over."""
        if self.finished:
            return True
        dt = max(0.0, t - self.last_t) if self.last_t is not None else 0.0
        self.last_t = t
        self._ingest(t)

        # --- safety
        refs_now = {i: self.last_ref[k] for k, i in enumerate(self.ids)}
        if self.safety_enabled or self.estop:
            dec = self.safety.evaluate(t, self.est, refs_now, self.comm_fail, self.estop)
        else:
            dec = SafetyDecision(mode=Mode.NOMINAL)
        self.last_decision = dec

        if dec.mode == Mode.KILL:
            for i in self.ids:
                try:
                    self.links[i].emergency_stop()
                except Exception:
                    pass
            self.events.add(t, "ERROR", "swarm", "EMERGENCY STOP: motors cut")
            self.mode = Mode.KILL
            self.finished = True
            self._log(t, np.zeros((self.n, 4)), dec)
            return True
        if dec.mode == Mode.LAND and self.mode != Mode.LAND:
            self._begin_land(t, dec)
        elif dec.mode in (Mode.NOMINAL, Mode.HOLD) and self.mode != Mode.LAND:
            self.mode = dec.mode
        for i in dec.lost:
            self._land_requested.add(i)

        # --- firmware takeoff hand-off
        if self.takeoff_wait and self.mode in (Mode.NOMINAL, Mode.HOLD):
            self._update_takeoff_wait(t)
            if self.safety.mode == Mode.LAND and self.mode != Mode.LAND:  # gave up waiting
                self._begin_land(t, SafetyDecision(mode=Mode.LAND, reasons=["takeoff did not complete"]))
                self.takeoff_wait = False

        # --- plan clock
        if self.mode == Mode.NOMINAL and not self.fw_landing and not self.takeoff_wait:
            self.plan_t = min(self.plan.duration, self.plan_t + dt)
        if self.takeoff_wait and self.mode in (Mode.NOMINAL, Mode.HOLD):
            # height belongs to the firmware's auto-takeoff; we only hold each drone over its slot
            ref_pos = np.array([[*self.plan.xy[k], self.est[i].pos[2]] for k, i in enumerate(self.ids)])
            ref_vel = np.zeros((self.n, 3))
        elif self.mode in (Mode.NOMINAL, Mode.HOLD):
            ref_pos, ref_vel = self.plan.sample(self.plan_t)
            if self.mode == Mode.HOLD:
                ref_vel = np.zeros_like(ref_vel)
            if self.plan_t >= self.plan.duration and not self.fw_landing:
                self._start_fw_landing(t, "plan complete")
        else:  # LAND: freeze xy, descend z at a fixed rate down to the plan floor
            rate = self.cfg.safety.land_rate
            ref_pos = np.zeros((self.n, 3))
            ref_vel = np.zeros((self.n, 3))
            zfloor = self.plan.z_floor
            for k in range(self.n):
                z = max(zfloor, self._land_z0[k] - rate * (t - self._land_t0))
                ref_pos[k] = (*self._land_xy[k], z)
                ref_vel[k, 2] = -rate if z > zfloor else 0.0
            if not self.fw_landing and all(self.est[i].pos[2] <= zfloor + 0.05 for i in self.ids):
                self._start_fw_landing(t, "controlled descent complete")
        self.last_ref = ref_pos

        # --- commands
        rc = np.full((self.n, 4), 1500, dtype=int)
        for k, i in enumerate(self.ids):
            if i in self._land_requested or self.fw_landing:
                if i not in self._land_sent:
                    if self._send(t, i, self.links[i].land):
                        self._land_sent.add(i)
                rc[k] = (1500, 1500, 1500, 1000)
                continue
            if i in dec.blind:
                cmd = self.ctl[i].neutral()
            elif self.takeoff_wait:
                if self.est[i].pos[2] >= 0.15:  # airborne: correct sideways drift, leave throttle alone
                    cmd, _ = self.ctl[i].compute(ref_pos[k], ref_vel[k], self.est[i].pos, self.est[i].vel, dt)
                    cmd = (cmd[0], cmd[1], cmd[2], 1500)
                else:  # still on the ground: never tilt
                    cmd = self.ctl[i].neutral()
            else:
                cmd, _ = self.ctl[i].compute(ref_pos[k], ref_vel[k], self.est[i].pos, self.est[i].vel, dt)
            rc[k] = cmd
            self._send(t, i, self.links[i].send_rc, *cmd)

        self._log(t, rc, dec)

        # --- completion
        if self.fw_landing:
            on_floor = all(self.est[i].pos[2] < 0.12 for i in self.ids)
            if on_floor:
                self._landed_since = self._landed_since if self._landed_since is not None else t
            else:
                self._landed_since = None
            timeout = t - self.fw_land_t > 12.0
            if (self._landed_since is not None and t - self._landed_since > 1.0) or timeout:
                for i in self.ids:
                    self._send(t, i, self.links[i].disarm)
                self.events.add(t, "INFO" if not timeout else "WARN", "swarm", "landed, disarmed")
                self.finished = True
        return self.finished

    def _start_fw_landing(self, t, why):
        self.fw_landing = True
        self.fw_land_t = t
        self.events.add(t, "INFO", "swarm", f"firmware landing: {why}")

    # ----------------------------------------------------------------- logs
    def _log(self, t, rc, dec):
        ages = [self.est[i].age_xy(t) for i in self.ids]
        self.log.add(
            t,
            self.plan_t,
            self.mode.value,
            self.plan.phase(self.plan_t),
            self.last_ref,
            [self.est[i].pos for i in self.ids],
            [self.est[i].vel for i in self.ids],
            rc,
            ages,
            [i in dec.blind for i in self.ids],
            truth=self.truth_fn() if self.truth_fn else None,
        )

    def snapshot(self) -> dict:
        """Compact live status for the monitor/dashboard."""
        est = np.array([self.est[i].pos for i in self.ids])
        err = np.linalg.norm(est - self.last_ref, axis=1)
        return {
            "mode": self.mode.value,
            "phase": self.plan.phase(self.plan_t),
            "plan_t": self.plan_t,
            "est": est,
            "ref": self.last_ref.copy(),
            "err": err,
            "min_sep": self.last_decision.min_sep,
        }
