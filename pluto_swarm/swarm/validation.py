"""Pre-flight validation of a planned swarm movement.

Nothing is armed unless every check here passes (see SwarmController.preflight).
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .config import SwarmConfig
from .trajectory import SwarmPlan


class PreflightError(RuntimeError):
    pass


@dataclass
class ValidationReport:
    ok: bool
    violations: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)

    def __str__(self):
        head = "PRE-FLIGHT OK" if self.ok else "PRE-FLIGHT FAILED"
        lines = [head] + [f"  - {v}" for v in self.violations]
        lines += [f"  {k}: {v:.3f}" for k, v in self.stats.items()]
        return "\n".join(lines)


def min_pairwise_distance(positions: np.ndarray):
    """positions (N,3) -> (min distance, i, j)."""
    n = len(positions)
    best, bi, bj = np.inf, -1, -1
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            if d < best:
                best, bi, bj = d, i, j
    return best, bi, bj


def validate_plan(cfg: SwarmConfig, plan: SwarmPlan, dt: float = 0.02) -> ValidationReport:
    viol: List[str] = []
    ts = np.arange(0.0, plan.duration + dt, dt)
    P = plan.sample_batch(ts)  # (T,N,3)
    n = plan.n
    lim, arena = cfg.limits, cfg.arena

    # --- configuration sanity
    w = cfg.wave
    if 2.0 * w.ramp > plan.cycle_len + 1e-9:
        viol.append(f"wave ramp ({w.ramp}s) x2 exceeds one drone's wave length ({plan.cycle_len}s)")
    if n < 2:
        viol.append("need at least 2 drones")
    if len({d.ip for d in cfg.drones}) != len(cfg.drones):
        viol.append("duplicate drone IP addresses in config")
    if len({d.marker_id for d in cfg.drones}) != len(cfg.drones):
        viol.append("duplicate marker ids in config")

    # --- inter-drone separation over the whole plan
    min_d, t_min, pair = np.inf, 0.0, (0, 0)
    for k in range(len(ts)):
        d, i, j = min_pairwise_distance(P[k])
        if d < min_d:
            min_d, t_min, pair = d, ts[k], (i, j)
    if min_d < lim.min_separation:
        viol.append(
            f"min separation {min_d:.2f} m between drones {pair[0]} and {pair[1]} at t={t_min:.1f}s "
            f"< limit {lim.min_separation:.2f} m"
        )

    # --- arena bounds (planned path must keep a margin from the walls)
    m = arena.planning_margin
    xs, ys, zs = P[..., 0], P[..., 1], P[..., 2]
    if xs.min() < arena.x_min + m or xs.max() > arena.x_max - m:
        viol.append(f"x range [{xs.min():.2f},{xs.max():.2f}] leaves arena minus {m} m margin")
    if ys.min() < arena.y_min + m or ys.max() > arena.y_max - m:
        viol.append(f"y range [{ys.min():.2f},{ys.max():.2f}] leaves arena minus {m} m margin")
    if zs.min() < 0.0 or zs.max() > arena.z_max:
        viol.append(f"z range [{zs.min():.2f},{zs.max():.2f}] outside [0,{arena.z_max}]")

    # --- kinematic limits
    V = np.gradient(P, dt, axis=0)
    A = np.gradient(V, dt, axis=0)
    vmax = float(np.linalg.norm(V, axis=2).max())
    amax = float(np.linalg.norm(A, axis=2).max())
    if vmax > lim.max_speed:
        viol.append(f"peak speed {vmax:.2f} m/s > limit {lim.max_speed:.2f} m/s")
    if amax > lim.max_accel:
        viol.append(f"peak acceleration {amax:.2f} m/s^2 > limit {lim.max_accel:.2f} m/s^2")

    stats = {
        "duration_s": plan.duration,
        "min_separation_m": float(min_d),
        "peak_speed_mps": vmax,
        "peak_accel_mps2": amax,
        "max_height_m": float(zs.max()),
    }
    return ValidationReport(ok=not viol, violations=viol, stats=stats)
