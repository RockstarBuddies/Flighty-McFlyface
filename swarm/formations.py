"""Formation geometry (line and circle) for N drones."""
import math

import numpy as np

from .config import SwarmConfig


def circle_radius(cfg: SwarmConfig) -> float:
    """Radius used for the circle. Grown when N is large so that neighbouring
    drones are at least `min_chord` apart (chord = 2 R sin(pi/N))."""
    n = cfg.n_drones
    f = cfg.formation
    if n < 2:
        return f.circle_radius
    needed = f.min_chord / (2.0 * math.sin(math.pi / n))
    return max(f.circle_radius, needed)


def circle_angles(n: int) -> np.ndarray:
    return 2.0 * math.pi * np.arange(n) / n


def formation_xy(cfg: SwarmConfig) -> np.ndarray:
    """(N, 2) plan-view slot of every drone. Drone i is the i-th slot, which is also
    its position in the wave order."""
    n = cfg.n_drones
    f = cfg.formation
    cx, cy = f.center
    if f.type == "line":
        offs = (np.arange(n) - (n - 1) / 2.0) * f.line_spacing
        if f.line_axis == "y":
            return np.stack([np.full(n, cx), cy + offs], axis=1)
        if f.line_axis == "x":
            return np.stack([cx + offs, np.full(n, cy)], axis=1)
        raise ValueError(f"line_axis must be 'x' or 'y', got {f.line_axis!r}")
    if f.type == "circle":
        r = circle_radius(cfg)
        th = circle_angles(n)
        return np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)
    raise ValueError(f"Unknown formation type {f.type!r}")


def wave_directions(cfg: SwarmConfig) -> np.ndarray:
    """(N, 3) unit vector along which drone i is displaced by the wave."""
    n = cfg.n_drones
    kind = cfg.wave.kind
    d = np.zeros((n, 3))
    if kind == "altitude":
        d[:, 2] = 1.0
    elif kind == "lateral":
        if cfg.formation.type == "line":
            if cfg.formation.line_axis == "y":
                d[:, 0] = 1.0
            else:
                d[:, 1] = 1.0
        else:  # circle: radial in/out
            th = circle_angles(n)
            d[:, 0] = np.cos(th)
            d[:, 1] = np.sin(th)
    else:
        raise ValueError(f"Unknown wave kind {kind!r}")
    return d
