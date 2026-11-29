"""Run a complete simulated flight and return everything needed for metrics/plots."""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .config import SwarmConfig
from .logging_utils import EventLog
from .runner import SwarmController
from .sim import SimDroneLink, SimPositionSource, SimWorld
from .trajectory import SwarmPlan


@dataclass
class SimResult:
    cfg: SwarmConfig
    plan: SwarmPlan
    arr: dict
    events: EventLog
    meas_stats: dict
    t_start: float
    controller: SwarmController
    world: SimWorld
    completed: bool = True


def run_simulation(
    cfg: SwarmConfig,
    closed_loop: bool = True,
    safety: bool = True,
    faults: Optional[List[dict]] = None,
    seed: Optional[int] = None,
    estop_at: Optional[float] = None,
    max_extra_time: float = 40.0,
    on_tick: Optional[Callable[[SwarmController, float], None]] = None,
    echo_events: bool = False,
) -> SimResult:
    """faults: list of dicts with times RELATIVE TO FLIGHT START (plan clock start):
        {"type": "camera_blackout", "drone": 1, "t0": 12, "t1": 12.3}   (drone -1 = all)
        {"type": "comm_blackout",   "drone": 2, "t0": 15, "t1": 17}
        {"type": "push",            "drone": 0, "t0": 10, "t1": 14, "acc": [0.8, 0.0, 0.0]}
    """
    plan = SwarmPlan(cfg)
    world = SimWorld(cfg, plan.xy, seed)
    links = {d.id: SimDroneLink(world, d.id) for d in cfg.drones}
    for lk in links.values():
        lk.connect()
    events = EventLog(echo=echo_events)
    ctl = SwarmController(
        cfg,
        plan,
        links,
        SimPositionSource(world),
        closed_loop=closed_loop,
        safety_enabled=safety,
        truth_fn=world.truth,
        events=events,
    )
    ctl.preflight()

    dt = cfg.dt
    t = 0.0
    while not ctl.localisation_ready(t):  # let the camera see every drone first
        t += dt
        world.advance_to(t)
        ctl.prepare(t)
        if t > 5.0:
            raise RuntimeError("localisation never became ready in simulation")
    ctl.check_drone_identity()
    t_start = t

    pushes = []
    for f in faults or []:
        if f["type"] == "camera_blackout":
            world.add_camera_blackout(f["drone"], t_start + f["t0"], t_start + f["t1"])
        elif f["type"] == "comm_blackout":
            world.add_comm_blackout(f["drone"], t_start + f["t0"], t_start + f["t1"])
        elif f["type"] == "push":
            pushes.append(f)
        else:
            raise ValueError(f"unknown fault type {f['type']}")

    ctl.start(t)
    done = False
    completed = True
    while not done:
        t += dt
        world.advance_to(t)
        tf = t - t_start
        for p in pushes:
            world.drones[p["drone"]].extra_acc = (
                np.array(p["acc"], float) if p["t0"] <= tf < p["t1"] else np.zeros(3)
            )
        if estop_at is not None and tf >= estop_at:
            ctl.emergency_stop()
        done = ctl.tick(t)
        if on_tick:
            on_tick(ctl, t)
        if tf > plan.duration + max_extra_time:
            events.add(t, "ERROR", "sim", "simulation time limit reached")
            completed = False
            break

    arr = ctl.log.finalize()
    arr["t"] = arr["t"] - t_start  # flight-relative time
    return SimResult(cfg, plan, arr, events, ctl.meas_stats, t_start, ctl, world, completed)
