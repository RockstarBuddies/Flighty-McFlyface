import numpy as np

from swarm.config import load_config
from swarm.session import ABORTED, DONE, FLYING, READY, SwarmSession
from swarm.sim import SimDroneLink, SimPositionSource, SimWorld
from swarm.trajectory import SwarmPlan


def build(overrides=None, start_xy=None, seed=1):
    ov = {"formation": {"type": "circle"}}
    ov.update(overrides or {})
    cfg = load_config(overrides=ov)
    plan = SwarmPlan(cfg)
    world = SimWorld(cfg, plan.xy if start_xy is None else start_xy, seed)
    links = {d.id: SimDroneLink(world, d.id) for d in cfg.drones}
    for l in links.values():
        l.connect()
    s = SwarmSession(cfg, links, SimPositionSource(world), truth_fn=world.truth)
    return s, world, cfg


def run(s, world, cfg, until_state, max_t=120.0, t0=0.0, on=None):
    t = t0
    while s.state not in until_state and t < t0 + max_t:
        t += cfg.dt
        world.advance_to(t)
        s.step(t)
        if on:
            on(s, t)
    return t


def test_session_runs_ready_then_flies_only_after_start_request():
    s, world, cfg = build()
    t = run(s, world, cfg, {READY})
    assert s.state == READY
    t = run(s, world, cfg, {FLYING}, max_t=1.0, t0=t)  # without a start request it stays READY
    assert s.state == READY and not any(d.armed for d in world.drones.values())
    s.request_start()
    t = run(s, world, cfg, {DONE}, t0=t)
    assert s.state == DONE and s.ctl.events.count("ERROR") == 0
    assert np.all(world.truth()[:, 2] < 0.05)


def test_session_aborts_on_failed_preflight_without_arming():
    s, world, cfg = build({"formation": {"type": "line", "line_spacing": 0.2}})
    assert s.state == ABORTED and "separation" in s.error
    assert not any(d.armed for d in world.drones.values())


def test_session_aborts_on_swapped_drones():
    cfg = load_config(overrides={"formation": {"type": "line"}})
    xy = SwarmPlan(cfg).xy.copy()
    xy[[0, 3]] = xy[[3, 0]]
    s, world, cfg = build({"formation": {"type": "line"}}, start_xy=xy)
    run(s, world, cfg, {READY, ABORTED})
    assert s.state == ABORTED and "marker id / IP" in s.error
    assert not any(d.armed for d in world.drones.values())


def test_session_aborts_if_localisation_never_arrives():
    s, world, cfg = build()
    world.add_camera_blackout(-1, 0.0, 100.0)
    s.localisation_timeout = 3.0
    run(s, world, cfg, {READY, ABORTED}, max_t=10)
    assert s.state == ABORTED and "localisation not ready" in s.error


def test_operator_land_request_lands_everyone():
    s, world, cfg = build()
    t = run(s, world, cfg, {READY})
    s.request_start()
    state = {"sent": False}

    def on(sess, t):
        if sess.t_start and t - sess.t_start > 12 and not state["sent"]:
            sess.request_land()
            state["sent"] = True

    run(s, world, cfg, {DONE}, t0=t, on=on)
    assert s.state == DONE and "LAND" in set(s.ctl.log.finalize()["mode"])
    assert np.all(world.truth()[:, 2] < 0.1)


def test_operator_estop_cuts_motors():
    s, world, cfg = build()
    t = run(s, world, cfg, {READY})
    s.request_start()
    flag = {"s": False}

    def on(sess, t):
        if sess.t_start and t - sess.t_start > 12 and not flag["s"]:
            sess.request_estop()
            flag["s"] = True

    run(s, world, cfg, {DONE}, t0=t, on=on)
    assert s.state == DONE and all(d.killed for d in world.drones.values())
