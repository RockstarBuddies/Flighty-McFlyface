import math

import numpy as np
import pytest

from swarm.config import load_config
from swarm.control import DroneController
from swarm.estimator import DroneEstimator
from swarm.formations import circle_radius, formation_xy
from swarm.interfaces import Measurement
from swarm.trajectory import SwarmPlan
from swarm.validation import min_pairwise_distance, validate_plan


def cfg_for(ftype="line", **extra):
    ov = {"formation": {"type": ftype}}
    ov.update(extra)
    return load_config(overrides=ov)


# ----------------------------------------------------------------- formations
@pytest.mark.parametrize("n", [2, 4, 7, 10])
def test_circle_neighbours_respect_min_chord(n):
    cfg = cfg_for("circle", n_drones=n)
    xy = formation_xy(cfg)
    d = [np.linalg.norm(xy[i] - xy[(i + 1) % n]) for i in range(n)]
    assert min(d) >= cfg.formation.min_chord - 1e-9


def test_line_is_straight_evenly_spaced_and_centred():
    cfg = cfg_for("line")
    xy = formation_xy(cfg)
    assert np.allclose(xy[:, 0], cfg.formation.center[0])
    assert np.allclose(np.diff(xy[:, 1]), cfg.formation.line_spacing)
    assert xy[:, 1].mean() == pytest.approx(cfg.formation.center[1])


def test_unknown_formation_rejected():
    with pytest.raises(ValueError):
        formation_xy(cfg_for("hexagon"))


# ----------------------------------------------------------------- trajectory
def test_wave_is_delayed_copy_across_drones():
    cfg = cfg_for("line")
    plan = SwarmPlan(cfg)
    t0 = plan.t_wave_start + 3.0
    d = plan.delay
    for i in range(1, cfg.n_drones):
        a = plan.wave_offset(t0)[0]
        b = plan.wave_offset(t0 + i * d)[i]
        assert a == pytest.approx(b, abs=1e-9)


def test_plan_starts_and_ends_on_ground_and_is_smooth():
    plan = SwarmPlan(cfg_for("circle"))
    p0, v0 = plan.sample(0.0)
    assert np.allclose(p0[:, 2], 0.0) and np.allclose(v0, 0.0)
    pe, _ = plan.sample(plan.duration)
    assert np.allclose(pe[:, 2], plan.z_floor)
    ts = np.linspace(0, plan.duration, 4000)
    P = plan.sample_batch(ts)
    assert np.abs(np.diff(P, axis=0)).max() < 0.02  # no jumps


def test_altitude_wave_keeps_plan_view_shape():
    plan = SwarmPlan(cfg_for("line"))
    for t in np.linspace(plan.t_wave_start, plan.t_wave_end, 50):
        assert np.allclose(plan.positions(t)[:, :2], plan.xy)


def test_lateral_wave_moves_in_plan_view():
    cfg = cfg_for("circle", wave={"kind": "lateral"})
    plan = SwarmPlan(cfg)
    t = plan.t_wave_start + 3.0
    assert not np.allclose(plan.positions(t)[:, :2], plan.xy)


# ----------------------------------------------------------------- validation
def test_default_plans_pass_preflight():
    for ftype in ("line", "circle"):
        cfg = cfg_for(ftype)
        assert validate_plan(cfg, SwarmPlan(cfg)).ok


def test_close_spacing_fails_preflight():
    cfg = cfg_for("line", formation={"type": "line", "line_spacing": 0.2})
    rep = validate_plan(cfg, SwarmPlan(cfg))
    assert not rep.ok and any("separation" in v for v in rep.violations)


def test_small_arena_fails_preflight():
    cfg = cfg_for("line", arena={"y_max": 2.0})
    rep = validate_plan(cfg, SwarmPlan(cfg))
    assert not rep.ok and any("y range" in v for v in rep.violations)


def test_speed_and_height_limits_enforced():
    cfg = cfg_for("line", wave={"amplitude": 0.9, "period": 1.5})
    rep = validate_plan(cfg, SwarmPlan(cfg))
    assert not rep.ok
    assert any("speed" in v or "acceleration" in v or "z range" in v for v in rep.violations)


def test_duplicate_ips_fail_preflight():
    cfg = cfg_for("line")
    cfg.drones[1].ip = cfg.drones[0].ip
    assert any("IP" in v for v in validate_plan(cfg, SwarmPlan(cfg)).violations)


def test_min_pairwise_distance():
    p = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0.0]])
    d, i, j = min_pairwise_distance(p)
    assert d == pytest.approx(3.0) and (i, j) == (0, 1)


def test_unknown_config_key_rejected():
    with pytest.raises(KeyError):
        load_config(overrides={"formation": {"nonsense": 1}})


# ------------------------------------------------------------------ estimator
def make_est():
    cfg = load_config()
    return DroneEstimator(0, cfg.estimator, cfg.arena), cfg


def test_estimator_rejects_nan_and_out_of_arena():
    e, _ = make_est()
    assert e.ingest(Measurement(0, 0.0, x=float("nan"), y=1.0), 0.0) == "invalid"
    assert e.ingest(Measurement(0, 0.0, x=50.0, y=1.0), 0.0) == "invalid"
    assert e.ingest(Measurement(0, 0.0, z=float("nan"), kind="baro"), 0.0) == "invalid"


def test_estimator_rejects_outlier_and_out_of_order():
    e, _ = make_est()
    t = 0.0
    for k in range(30):
        t = k / 30
        e.predict(t)
        e.ingest(Measurement(0, t, x=1.5, y=1.5), t)
    assert e.ingest(Measurement(0, t + 0.01, x=2.4, y=1.5), t + 0.02) == "outlier"
    assert abs(e.pos[0] - 1.5) < 0.02  # outlier did not drag the estimate
    assert e.ingest(Measurement(0, 0.1, x=1.5, y=1.5), t + 0.03) == "stale"


def test_estimator_tracks_moving_target_with_latency():
    e, _ = make_est()
    rng = np.random.default_rng(0)
    v, lat = 0.5, 0.06
    for k in range(1, 200):
        t_now = k / 30
        t_meas = t_now - lat
        e.predict(t_now)
        e.ingest(Measurement(0, t_meas, x=1.0 + v * t_meas + rng.normal(0, 0.01), y=1.5), t_now)
    truth_x = 1.0 + v * (199 / 30)
    assert abs(e.pos[0] - truth_x) < 0.05
    assert abs(e.vel[0] - v) < 0.1


def test_estimator_reinitialises_after_real_jump():
    e, cfg = make_est()
    for k in range(20):
        t = k / 30
        e.predict(t)
        e.ingest(Measurement(0, t, x=1.0, y=1.0), t)
    t = 1.0
    for k in range(cfg.estimator.reinit_after_rejects + 1):
        t += 1 / 30
        e.predict(t)
        e.ingest(Measurement(0, t, x=2.0, y=1.0), t)
    assert abs(e.pos[0] - 2.0) < 0.1


# ------------------------------------------------------------------- control
def test_controller_neutral_when_on_target():
    c = DroneController(load_config().control)
    rc, _ = c.compute([1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0], 0.03)
    assert rc[0] == rc[1] == rc[3] == 1500 or abs(rc[3] - 1500) <= 2
    assert rc[2] == 1500


def test_controller_output_always_within_rc_range():
    c = DroneController(load_config().control)
    for _ in range(200):
        rc, _ = c.compute([5, 5, 5], [3, 3, 3], [0, 0, 0], [-3, -3, -3], 0.03)
        assert all(1000 <= v <= 2000 for v in rc)


def test_controller_direction_signs():
    c = DroneController(load_config().control)
    rc, _ = c.compute([1.5, 1.0, 1], [0, 0, 0], [1.0, 1.0, 1], [0, 0, 0], 0.03)
    assert rc[1] > 1500  # target is +x -> pitch forward
    rc, _ = c.compute([1.0, 1.5, 1], [0, 0, 0], [1.0, 1.0, 1], [0, 0, 0], 0.03)
    assert rc[0] > 1500  # target is +y -> roll right
    rc, _ = c.compute([1, 1, 1.5], [0, 0, 0], [1, 1, 1.0], [0, 0, 0], 0.03)
    assert rc[3] > 1500  # target higher -> more throttle


def test_integral_is_bounded():
    c = DroneController(load_config().control)
    for _ in range(5000):
        c.compute([3, 3, 1], [0, 0, 0], [0, 0, 1], [0, 0, 0], 0.03)
    lim = load_config().control.int_limit_xy
    assert np.all(np.abs(c.i_v) <= lim + 1e-9)
