import numpy as np
import pytest

from swarm.config import load_config
from swarm.runner import SwarmController
from swarm.simulate import run_simulation
from swarm.validation import PreflightError


def cfg_for(ftype, **extra):
    ov = {"formation": {"type": ftype}}
    ov.update(extra)
    return load_config(overrides=ov)


def wave_rms(r):
    a = r.arr
    err = np.linalg.norm(a["truth"] - a["ref"], axis=2)
    m = a["phase"] == "wave"
    return float(np.sqrt((err[m] ** 2).mean()))


def errors(r):
    return [e for e in r.events.events if e["level"] == "ERROR"]


@pytest.mark.parametrize("ftype", ["line", "circle"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_nominal_flight_is_accurate_and_clean(ftype, seed):
    r = run_simulation(cfg_for(ftype), seed=seed)
    assert r.completed
    assert not errors(r)
    assert wave_rms(r) < 0.10
    assert np.all(r.arr["truth"][-1, :, 2] < 0.05)  # everyone landed


@pytest.mark.parametrize("n", [3, 6, 10])
def test_scales_with_drone_count(n):
    r = run_simulation(cfg_for("circle", n_drones=n))
    assert r.completed and not errors(r)
    assert r.arr["truth"].shape[1] == n


def test_closed_loop_beats_open_loop_by_a_lot():
    closed = wave_rms(run_simulation(cfg_for("circle")))
    opened = wave_rms(run_simulation(cfg_for("circle"), closed_loop=False, safety=False))
    assert opened > 10 * closed


def test_true_separation_stays_safe_in_nominal_flight():
    r = run_simulation(cfg_for("circle"))
    T = r.arr["truth"]
    d = min(
        np.linalg.norm(T[:, i] - T[:, j], axis=1).min()
        for i in range(T.shape[1])
        for j in range(i + 1, T.shape[1])
    )
    assert d > r.cfg.limits.min_separation


def test_short_camera_dropout_holds_then_resumes():
    r = run_simulation(cfg_for("circle"), faults=[{"type": "camera_blackout", "drone": 1, "t0": 12, "t1": 12.4}])
    modes = set(r.arr["mode"])
    assert "HOLD" in modes and "LAND" not in modes
    assert r.completed and not errors(r)


def test_long_camera_loss_triggers_controlled_landing():
    r = run_simulation(cfg_for("circle"), faults=[{"type": "camera_blackout", "drone": 1, "t0": 12, "t1": 20}])
    assert "LAND" in set(r.arr["mode"])
    assert np.all(r.arr["truth"][-1, :, 2] < 0.1)


def test_comm_loss_triggers_landing():
    r = run_simulation(cfg_for("circle"), faults=[{"type": "comm_blackout", "drone": 2, "t0": 12, "t1": 20}])
    assert "LAND" in set(r.arr["mode"])


def test_emergency_stop_cuts_motors():
    r = run_simulation(cfg_for("circle"), estop_at=12.0)
    assert r.arr["mode"][-1] == "KILL"
    assert all(d.killed for d in r.world.drones.values())


def test_disturbance_is_rejected():
    r = run_simulation(
        cfg_for("circle"), faults=[{"type": "push", "drone": 0, "t0": 10, "t1": 13, "acc": [1.0, 0.0, 0.0]}]
    )
    assert r.completed and not errors(r)
    assert wave_rms(r) < 0.15


def test_preflight_blocks_unsafe_plan():
    cfg = cfg_for("line", formation={"type": "line", "line_spacing": 0.2})
    with pytest.raises(PreflightError):
        run_simulation(cfg)


def test_swapped_drone_identity_is_caught_before_arming():
    cfg = cfg_for("line")
    from swarm.sim import SimDroneLink, SimPositionSource, SimWorld
    from swarm.trajectory import SwarmPlan

    plan = SwarmPlan(cfg)
    swapped = plan.xy.copy()
    swapped[[0, 3]] = swapped[[3, 0]]  # operator put drones 0 and 3 in each other's spots
    world = SimWorld(cfg, swapped)
    links = {d.id: SimDroneLink(world, d.id) for d in cfg.drones}
    ctl = SwarmController(cfg, plan, links, SimPositionSource(world))
    t = 0.0
    while not ctl.localisation_ready(t):
        t += cfg.dt
        world.advance_to(t)
        ctl.prepare(t)
    with pytest.raises(PreflightError):
        ctl.check_drone_identity()
    assert not any(d.armed for d in world.drones.values())


def test_runs_are_reproducible_for_a_seed():
    a = run_simulation(cfg_for("line"), seed=5).arr["truth"]
    b = run_simulation(cfg_for("line"), seed=5).arr["truth"]
    assert np.allclose(a, b)


def test_firmware_takeoff_mode_flies_the_plan():
    r = run_simulation(cfg_for("circle", timing={"takeoff_mode": "firmware"}))
    assert r.completed and not errors(r) and wave_rms(r) < 0.12
    assert "all drones airborne" in " ".join(e["msg"] for e in r.events.events)


def test_firmware_takeoff_that_never_reaches_height_lands_safely():
    # simulated auto-takeoff stops at 0.2 m but the controller insists on 0.5 m
    r = run_simulation(cfg_for("circle", timing={"takeoff_mode": "firmware", "takeoff_wait_max": 4.0}, sim={"auto_takeoff_height": 0.2}))
    msgs = " ".join(e["msg"] for e in r.events.events)
    assert "takeoff not complete" in msgs
    assert "LAND" in set(r.arr["mode"])
    assert "wave" not in set(r.arr["phase"])
    assert np.all(r.arr["truth"][-1, :, 2] < 0.1)


def test_live_monitor_prints_and_writes_status(tmp_path, capsys):
    import json

    from swarm.monitor import LiveMonitor

    mon = LiveMonitor(print_hz=2.0, status_path=str(tmp_path / "live.jsonl"))
    run_simulation(cfg_for("circle"), on_tick=lambda ctl, t: mon.update(ctl, t))
    mon.close()
    out = capsys.readouterr().out
    assert "NOMINAL" in out and "err[cm]" in out
    rows = [json.loads(l) for l in open(tmp_path / "live.jsonl")]
    assert len(rows) > 20
    r = rows[len(rows) // 2]
    assert len(r["est"]) == 4 and len(r["target"]) == 4 and len(r["err_m"]) == 4 and "mode" in r


def test_replay_gif_is_created(tmp_path):
    from swarm.monitor import render_replay

    r = run_simulation(cfg_for("circle"))
    p = render_replay(r.arr, r.plan, r.cfg, str(tmp_path / "x.gif"), stride=30)
    import os

    assert os.path.getsize(p) > 5000


def test_flightlog_csv_roundtrip_and_hardware_style_metrics(tmp_path):
    """A saved log reloads to the same arrays, and metrics computed from the camera estimate
    (what hardware has) are close to the simulation-truth metrics."""
    from swarm.logging_utils import load_flightlog_csv
    from swarm.metrics import summarise_arrays

    r = run_simulation(cfg_for("circle"))
    p = tmp_path / "log.csv"
    r.controller.log.save_csv(str(p))
    arr = load_flightlog_csv(str(p))
    ref = r.controller.log.finalize()
    assert arr["ref"].shape == ref["ref"].shape
    assert np.allclose(arr["est"], ref["est"], atol=1e-3) and np.allclose(arr["truth"], ref["truth"], atol=1e-3)
    assert list(arr["phase"]) == list(ref["phase"]) and list(arr["mode"]) == list(ref["mode"])
    arr["truth"][:] = np.nan  # pretend there was no ground truth, as on hardware
    m = summarise_arrays(arr, r.cfg, r.plan, r.cfg.dt, None, use="est")
    assert "camera" in m["position_source"]
    truth_rms = np.sqrt(((np.linalg.norm(ref["truth"] - ref["ref"], axis=2)[ref["phase"] == "wave"]) ** 2).mean())
    assert abs(m["wave_tracking"]["rms_3d_m"] - truth_rms) < 0.03
    assert m["localisation"] == {}  # cannot be computed without ground truth
