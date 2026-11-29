"""Flight session state machine shared by the hardware script and the ROS 2 node.

    PREFLIGHT_FAILED / NOT_READY(identity mismatch) -> ABORTED (nothing was armed)
    WAIT_LOCALISATION -> READY -> (request_start) -> FLYING -> DONE

Call step(t) at the control rate. Operator requests may be made at any time:
request_start(), request_land(), request_estop().
"""
from typing import Dict, Optional

from .config import SwarmConfig
from .interfaces import DroneInterface, PositionSource
from .logging_utils import EventLog
from .runner import SwarmController
from .trajectory import SwarmPlan
from .validation import PreflightError

WAIT_LOCALISATION, READY, FLYING, DONE, ABORTED = "WAIT_LOCALISATION", "READY", "FLYING", "DONE", "ABORTED"


class SwarmSession:
    def __init__(self, cfg: SwarmConfig, links: Dict[int, DroneInterface], source: PositionSource,
                 events: Optional[EventLog] = None, truth_fn=None, localisation_timeout: float = 15.0):
        self.cfg = cfg
        self.plan = SwarmPlan(cfg)
        self.events = events or EventLog()
        self.ctl = SwarmController(cfg, self.plan, links, source, truth_fn=truth_fn, events=self.events)
        self.state = WAIT_LOCALISATION
        self.error: Optional[str] = None
        self.localisation_timeout = localisation_timeout
        self._t_first: Optional[float] = None
        self._start_requested = False
        self._land_requested = False
        self._estop_requested = False
        self.t_start: Optional[float] = None
        try:
            self.preflight_report = self.ctl.preflight()
        except PreflightError as e:
            self._abort(str(e))

    def _abort(self, msg: str):
        self.state, self.error = ABORTED, msg
        self.events.add(0.0, "ERROR", "session", f"aborted before arming: {msg.splitlines()[0]}")

    # ------------------------------------------------------------ operator
    def request_start(self):
        self._start_requested = True

    def request_land(self):
        self._land_requested = True

    def request_estop(self):
        self._estop_requested = True
        self.ctl.emergency_stop()

    # ---------------------------------------------------------------- step
    def step(self, t: float) -> str:
        if self.state in (DONE, ABORTED):
            return self.state
        if self.state in (WAIT_LOCALISATION, READY):
            self.ctl.prepare(t)
            if self._t_first is None:
                self._t_first = t
            if self.state == WAIT_LOCALISATION:
                if self.ctl.localisation_ready(t):
                    try:
                        self.ctl.check_drone_identity()
                    except PreflightError as e:
                        self._abort(str(e))
                        return self.state
                    self.state = READY
                    self.events.add(t, "INFO", "session", "localisation OK, drone identities match their slots")
                elif t - self._t_first > self.localisation_timeout:
                    self._abort(f"localisation not ready after {self.localisation_timeout:.0f}s "
                                "(is every drone visible and its altitude telemetry arriving?)")
                return self.state
            if self._start_requested:  # READY
                self.ctl.start(t)
                self.t_start = t
                self.state = FLYING
            return self.state
        # FLYING
        if self._land_requested and not self._estop_requested:
            self._land_requested = False
            self.ctl.safety.force_land(t, "operator request")
        done = self.ctl.tick(t)
        if done:
            self.state = DONE
        return self.state
