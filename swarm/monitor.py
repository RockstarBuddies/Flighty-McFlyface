"""Monitoring: live console/status-file output for runs, and animated replays of flight logs."""
import json
import time
from typing import Optional

import numpy as np

from .runner import SwarmController

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, SUB, GRID = "#191919", "#666666", "#dddddd"
MODE_COL = {"NOMINAL": "#00b894", "HOLD": "#f2a600", "LAND": "#ec4647", "KILL": "#191919"}


def format_status(snap: dict, t: float) -> str:
    err = " ".join(f"{e * 100:4.0f}" for e in snap["err"])
    sep = snap["min_sep"]
    sep_s = "  -- " if not np.isfinite(sep) else f"{sep:4.2f}m"
    return (
        f"t={t:7.2f}s plan={snap['plan_t']:5.1f}s {snap['mode']:7s} {snap['phase']:9s} "
        f"err[cm]=[{err}] min_sep={sep_s}"
    )


class LiveMonitor:
    """Call update(controller, t) every control cycle. Prints ~2 lines/s and appends a JSON line
    to `status_path` (positions, targets, errors, mode) that any dashboard can tail."""

    def __init__(self, print_hz: float = 2.0, status_path: Optional[str] = None, echo: bool = True):
        self.period = 1.0 / print_hz
        self.status_path = status_path
        self.echo = echo
        self._last = -1e9
        self._f = open(status_path, "w") if status_path else None

    def update(self, ctl: SwarmController, t: float):
        if t - self._last < self.period:
            return
        self._last = t
        snap = ctl.snapshot()
        if self.echo:
            print(format_status(snap, t))
        if self._f:
            rec = {
                "t": round(t, 3), "mode": snap["mode"], "phase": snap["phase"], "plan_t": round(snap["plan_t"], 3),
                "est": np.round(snap["est"], 4).tolist(), "target": np.round(snap["ref"], 4).tolist(),
                "err_m": np.round(snap["err"], 4).tolist(),
                "min_sep_m": None if not np.isfinite(snap["min_sep"]) else round(snap["min_sep"], 4),
                "warnings": ctl.events.count("WARN"), "errors": ctl.events.count("ERROR"),
            }
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()

    def close(self):
        if self._f:
            self._f.close()


def render_replay(arr: dict, plan, cfg, path: str, fps: int = 12, stride: int = 3, use: str = "truth"):
    """Animated GIF: plan view (targets = hollow, actual = filled, error lines), height bars,
    and a status banner. `use` = 'truth' (simulation) or 'est' (hardware: what the camera saw)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    pos = arr[use] if not np.isnan(arr[use]).all() else arr["est"]
    ref, T = arr["ref"], arr["t"]
    n = pos.shape[1]
    frames = list(range(0, len(T), stride))
    a = cfg.arena
    fig = plt.figure(figsize=(8.4, 4.2), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[0.16, 1])
    ax_t = fig.add_subplot(gs[0, :])
    ax_t.axis("off")
    ax = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    ax.set_xlim(a.x_min - 0.1, a.x_max + 0.1)
    ax.set_ylim(a.y_min - 0.1, a.y_max + 0.1)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((a.x_min, a.y_min), a.x_max - a.x_min, a.y_max - a.y_min, fill=False, ec=SUB, lw=1))
    ax.set_title("plan view (hollow = target)", fontsize=9)
    ax.grid(color=GRID, lw=0.5)
    tg = [ax.plot([], [], "o", ms=11, mfc="none", mec=C[i], mew=1.6)[0] for i in range(n)]
    ac = [ax.plot([], [], "o", ms=6, color=C[i])[0] for i in range(n)]
    er = [ax.plot([], [], "-", lw=1, color=C[i])[0] for i in range(n)]
    trail = [ax.plot([], [], "-", lw=0.6, color=C[i], alpha=0.5)[0] for i in range(n)]
    ax2.set_xlim(-0.6, n - 0.4)
    ax2.set_ylim(0, a.z_max)
    ax2.set_xticks(range(n), [f"drone {i}" for i in range(n)], fontsize=8)
    ax2.set_ylabel("height (m)")
    ax2.set_title("height (bar = actual, line = target)", fontsize=9)
    ax2.grid(color=GRID, lw=0.5, axis="y")
    bars = ax2.bar(range(n), np.zeros(n), color=C[:n], width=0.5)
    tl = [ax2.plot([i - 0.35, i + 0.35], [0, 0], color=INK, lw=2)[0] for i in range(n)]
    banner = ax_t.text(0.0, 0.5, "", fontsize=10, va="center", family="monospace")

    def draw(k):
        f = frames[k]
        for i in range(n):
            tg[i].set_data([ref[f, i, 0]], [ref[f, i, 1]])
            ac[i].set_data([pos[f, i, 0]], [pos[f, i, 1]])
            er[i].set_data([ref[f, i, 0], pos[f, i, 0]], [ref[f, i, 1], pos[f, i, 1]])
            lo = max(0, f - 60)
            trail[i].set_data(pos[lo : f + 1, i, 0], pos[lo : f + 1, i, 1])
            bars[i].set_height(max(0.0, pos[f, i, 2]))
            tl[i].set_ydata([ref[f, i, 2], ref[f, i, 2]])
        e = np.linalg.norm(pos[f] - ref[f], axis=1)
        mode = str(arr["mode"][f])
        banner.set_text(f"t={T[f]:5.1f}s  {mode:7s}  phase={arr['phase'][f]:9s}  max err={e.max() * 100:4.1f} cm")
        banner.set_color(MODE_COL.get(mode, INK))
        return tg + ac + er + trail + list(bars) + tl + [banner]

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
