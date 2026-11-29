"""Performance metrics computed from a SimResult (or from a hardware flight log that
has the same arrays; on hardware `truth` is the camera estimate or an independent
reference, and the report must say so).

All metrics are computed over explicit phases so that numbers are comparable:
  wave   = while the plan clock is inside the wave window
  flight = takeoff .. landing (everything the plan covers)
"""
from itertools import combinations
from typing import Dict

import numpy as np


def _phase_mask(a, phases):
    return np.isin(a["phase"], phases)


def tracking_error(a, phases=("wave",), use="truth") -> Dict[str, float]:
    """3D / horizontal / vertical error between where drones were and where the plan said."""
    m = _phase_mask(a, phases)
    if not m.any():
        return {}
    d = a[use][m] - a["ref"][m]  # (T,N,3)
    e3 = np.linalg.norm(d, axis=2)
    exy = np.linalg.norm(d[..., :2], axis=2)
    ez = np.abs(d[..., 2])
    per_drone = np.sqrt((e3**2).mean(axis=0))
    return {
        "rms_3d_m": float(np.sqrt((e3**2).mean())),
        "rms_xy_m": float(np.sqrt((exy**2).mean())),
        "rms_z_m": float(np.sqrt((ez**2).mean())),
        "p95_3d_m": float(np.percentile(e3, 95)),
        "max_3d_m": float(e3.max()),
        "per_drone_rms_3d_m": per_drone.round(4).tolist(),
    }


def shape_error(a, formation: str, plan_xy: np.ndarray, phases=("wave",), use="truth") -> Dict[str, float]:
    """How well the plan-view SHAPE is kept (independent of where the shape sits).

    line  : RMS lateral distance of the drones from their best-fit straight line.
    circle: RMS deviation of drone radii (about the centroid) from their mean radius.
    Also reports the neighbour-spacing error against the plan."""
    m = _phase_mask(a, phases)
    P = a[use][m][..., :2]  # (T,N,2)
    out: Dict[str, float] = {}
    n = P.shape[1]
    if formation == "line":
        devs = []
        for p in P:
            c = p.mean(axis=0)
            u, s, vt = np.linalg.svd(p - c)
            normal = vt[-1]
            devs.append(((p - c) @ normal))
        out["line_straightness_rms_m"] = float(np.sqrt((np.array(devs) ** 2).mean()))
        order = np.argsort(plan_xy[:, 1] if np.ptp(plan_xy[:, 1]) > np.ptp(plan_xy[:, 0]) else plan_xy[:, 0])
        pairs = list(zip(order[:-1], order[1:]))
    else:
        r = np.linalg.norm(P - P.mean(axis=1, keepdims=True), axis=2)
        out["circle_radius_dev_rms_m"] = float(np.sqrt(((r - r.mean(axis=1, keepdims=True)) ** 2).mean()))
        pairs = [(i, (i + 1) % n) for i in range(n)]
    planned = np.array([np.linalg.norm(plan_xy[i] - plan_xy[j]) for i, j in pairs])
    actual = np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i, j in pairs], axis=1)
    out["neighbour_spacing_err_rms_m"] = float(np.sqrt(((actual - planned) ** 2).mean()))
    return out


def separation(a, use="truth") -> Dict[str, float]:
    T = a[use]
    n = T.shape[1]
    best = np.inf
    series = np.full(len(T), np.inf)
    for i, j in combinations(range(n), 2):
        d = np.linalg.norm(T[:, i] - T[:, j], axis=1)
        series = np.minimum(series, d)
    # ignore the instant on the ground before takeoff, where drones are at their slots
    return {"min_separation_m": float(series.min()), "series": series}


def wave_sync(a, plan, dt: float, use="truth") -> Dict[str, float]:
    """Timing of each drone's altitude wave versus the plan, by cross-correlation.

    lag > 0 means the real drone is LATE. Reports each drone's lag and the error in
    the delay between neighbouring drones (the property that makes it look like a wave)."""
    m = _phase_mask(a, ["wave"])
    if not m.any() or plan.cfg.wave.kind != "altitude":
        return {}
    ref = a["ref"][m][..., 2]
    tru = a[use][m][..., 2]
    n = ref.shape[1]
    lags = []
    maxk = int(round(0.6 / dt))
    for i in range(n):
        r = ref[:, i] - ref[:, i].mean()
        t = tru[:, i] - tru[:, i].mean()
        best_k, best_c = 0, -np.inf
        cs = []
        for k in range(-maxk, maxk + 1):
            if k >= 0:
                c = float(np.dot(r[: len(r) - k], t[k:]))
            else:
                c = float(np.dot(r[-k:], t[: len(t) + k]))
            cs.append(c)
            if c > best_c:
                best_c, best_k = c, k
        # parabolic refinement
        idx = best_k + maxk
        if 0 < idx < len(cs) - 1:
            y0, y1, y2 = cs[idx - 1], cs[idx], cs[idx + 1]
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        else:
            frac = 0.0
        lags.append((best_k + frac) * dt)
    lags = np.array(lags)
    neigh = np.diff(lags)  # actual-minus-planned neighbour delay error
    return {
        "lag_per_drone_ms": (lags * 1000).round(1).tolist(),
        "lag_mean_ms": float(lags.mean() * 1000),
        "neighbour_delay_error_rms_ms": float(np.sqrt((neigh**2).mean()) * 1000),
        "neighbour_delay_error_max_ms": float(np.abs(neigh).max() * 1000),
        "planned_neighbour_delay_s": float(plan.delay),
    }


def localisation(a, meas_stats: dict) -> Dict[str, float]:
    """Estimate vs true position (only meaningful in simulation, where truth is known)."""
    if np.isnan(a["truth"]).all():
        return {}
    d = a["est"] - a["truth"]
    exy = np.linalg.norm(d[..., :2], axis=2)
    ez = np.abs(d[..., 2])
    total = sum(meas_stats.values())
    return {
        "est_rms_xy_m": float(np.sqrt((exy**2).mean())),
        "est_rms_z_m": float(np.sqrt((ez**2).mean())),
        "est_p95_xy_m": float(np.percentile(exy, 95)),
        "meas_total": int(total),
        "meas_rejected_outlier": int(meas_stats.get("outlier", 0)),
        "meas_rejected_invalid": int(meas_stats.get("invalid", 0)),
        "meas_rejected_stale": int(meas_stats.get("stale", 0)),
    }


def mode_summary(a, dt) -> Dict[str, float]:
    out = {}
    for mode in ("NOMINAL", "HOLD", "LAND", "KILL"):
        out[f"time_in_{mode}_s"] = float((a["mode"] == mode).sum() * dt)
    return out


def summarise_arrays(a, cfg, plan, dt: float, meas_stats=None, use: str = "truth", completed: bool = True) -> Dict[str, object]:
    """Metrics from log arrays. use='truth' (simulation) or 'est' (hardware: the camera estimate is
    the only position information, so these numbers include any localisation error)."""
    sep = separation(a, use=use)
    sep.pop("series")
    all_ph = ("takeoff", "pre_hold", "wave", "post_hold", "landing")
    return {
        "position_source": "simulation ground truth" if use == "truth" else "camera/sensor estimate (no independent ground truth)",
        "completed": bool(completed),
        "flight_duration_s": float(a["t"][-1]),
        "wave_tracking": tracking_error(a, ("wave",), use=use),
        "whole_flight_tracking": tracking_error(a, all_ph, use=use),
        "hover_tracking": tracking_error(a, ("pre_hold", "post_hold"), use=use),
        "shape": shape_error(a, cfg.formation.type, plan.xy, use=use),
        "separation": sep,
        "sync": wave_sync(a, plan, dt, use=use),
        "localisation": localisation(a, meas_stats or {}),
        "modes": mode_summary(a, dt),
    }


def summarise(result, dt: float) -> Dict[str, object]:
    out = summarise_arrays(result.arr, result.cfg, result.plan, dt, result.meas_stats, "truth", result.completed)
    out["events"] = {"warn": result.events.count("WARN"), "error": result.events.count("ERROR")}
    return out
