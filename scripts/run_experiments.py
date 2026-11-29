"""Run every simulation experiment used in the performance report.

    python scripts/run_experiments.py [--out results] [--seeds 20]

Writes flight logs (CSV), event logs, metrics.json and PNG figures. Every number in
the performance report comes from this script. SIMULATION ONLY - hardware results must
be produced separately and reported separately.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swarm.config import load_config
from swarm.metrics import separation, summarise
from swarm.simulate import run_simulation

# validated categorical slots 1-4 (blue, orange, aqua, yellow) + neutral inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, SUB, GRID, REF = "#191919", "#666666", "#dddddd", "#8a8a8a"
MARK = ["o", "s", "^", "D"]
DASH = ["-", "--", "-.", ":"]

plt.rcParams.update(
    {
        "figure.dpi": 140, "savefig.dpi": 140, "font.size": 9, "axes.edgecolor": SUB,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": SUB, "ytick.color": SUB,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlesize": 10, "axes.titleweight": "bold",
    }
)


def cfg_for(ftype, **extra):
    ov = {"formation": {"type": ftype}}
    ov.update(extra)
    return load_config(overrides=ov)


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def shade_wave(ax, r):
    t0, t1 = r.plan.wave_window
    ax.axvspan(t0, t1, color="#eeeeee", zorder=0, lw=0)


# --------------------------------------------------------------------- figures
def fig_altitude(r, title, out, name):
    a = r.arr
    n = a["truth"].shape[1]
    fig, axs = plt.subplots(n, 1, figsize=(7.2, 1.6 * n + 0.8), sharex=True)
    for i in range(n):
        ax = axs[i]
        shade_wave(ax, r)
        ax.plot(a["plan_t"], a["ref"][:, i, 2], color=REF, lw=1.6, label="plan")
        ax.plot(a["plan_t"], a["truth"][:, i, 2], color=C[0], lw=1.2, label="actual (sim truth)")
        ax.set_ylabel(f"drone {i}\nheight (m)")
        ax.text(0.995, 0.88, f"RMS 3D err {np.sqrt((np.linalg.norm(a['truth'][:, i] - a['ref'][:, i], axis=1) ** 2).mean()):.3f} m",
                transform=ax.transAxes, ha="right", va="top", color=SUB, fontsize=8)
    axs[0].legend(loc="upper left", ncol=2, fontsize=8)
    axs[-1].set_xlabel("plan time (s)   [grey band = wave window]")
    axs[0].set_title(title)
    return save(fig, out, name)


def fig_plan_view(r, title, out, name):
    a = r.arr
    n = a["truth"].shape[1]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.2), gridspec_kw={"width_ratios": [1, 1]})
    ax = axs[0]
    cfg = r.cfg.arena
    ax.add_patch(plt.Rectangle((cfg.x_min, cfg.y_min), cfg.x_max - cfg.x_min, cfg.y_max - cfg.y_min, fill=False, ec=SUB, lw=1))
    ax.add_patch(plt.Rectangle((cfg.x_min + cfg.planning_margin, cfg.y_min + cfg.planning_margin),
                               cfg.x_max - cfg.x_min - 2 * cfg.planning_margin,
                               cfg.y_max - cfg.y_min - 2 * cfg.planning_margin, fill=False, ec=SUB, lw=0.8, ls=":"))
    for i in range(n):
        ax.plot(r.plan.xy[i, 0], r.plan.xy[i, 1], marker=MARK[i], ms=7, color=C[i], mec=INK, ls="none", label=f"drone {i}")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Planned formation in the arena")
    ax.text(0.04, 0.04, "dotted line = planning margin", transform=ax.transAxes, fontsize=7.5, color=SUB)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8)
    ax = axs[1]
    m = np.isin(a["phase"], ["pre_hold", "wave", "post_hold"])
    for i in range(n):
        d = (a["truth"][m, i, :2] - r.plan.xy[i]) * 100
        ax.plot(d[:, 0], d[:, 1], color=C[i], lw=0.7, ls=DASH[i], alpha=0.9)
    for rad in (5, 10):
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, ec=SUB, lw=0.7, ls=":"))
        ax.text(rad * 0.71, rad * 0.71, f"{rad} cm", fontsize=7.5, color=SUB)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)
    lim = max(12, np.abs(np.concatenate([(a["truth"][m, i, :2] - r.plan.xy[i]) * 100 for i in range(n)])).max() * 1.1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x error (cm)")
    ax.set_ylabel("y error (cm)")
    ax.set_title("Horizontal deviation from slot\n(hover + wave phases)")
    fig.suptitle(title, fontweight="bold", fontsize=10, y=1.02)
    fig.tight_layout()
    return save(fig, out, name)


def fig_wave_overlay(r, title, out, name):
    a = r.arr
    n = a["truth"].shape[1]
    t0, t1 = r.plan.wave_window
    m = (a["plan_t"] >= t0 - 1) & (a["plan_t"] <= t1 + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    shade_wave(ax, r)
    for i in range(n):
        ax.plot(a["plan_t"][m], a["truth"][m, i, 2], color=C[i], lw=1.3, ls=DASH[i], label=f"drone {i}")
    ax.set_xlabel("plan time (s)")
    ax.set_ylabel("height (m)")
    ax.set_title(title)
    ax.legend(ncol=4, loc="upper right", fontsize=8)
    return save(fig, out, name)


def fig_separation(results, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for (label, r), col, ls in zip(results.items(), C, DASH):
        s = separation(r.arr)["series"]
        ax.plot(r.arr["t"], s, color=col, ls=ls, lw=1.4, label=label)
    lim = r.cfg.limits.min_separation
    ax.axhline(lim, color=INK, lw=0.8, ls=":")
    ax.text(0.5, lim + 0.02, f"planning limit {lim:.2f} m", color=SUB, fontsize=8)
    ax.axhline(r.cfg.safety.sep_crit, color="#ec4647", lw=0.8, ls=":")
    ax.text(0.5, r.cfg.safety.sep_crit - 0.06, f"runtime-critical {r.cfg.safety.sep_crit:.2f} m", color=SUB, fontsize=8)
    ax.set_ylim(0, None)
    ax.set_xlabel("flight time (s)")
    ax.set_ylabel("closest pair of drones (m)")
    ax.set_title("Minimum inter-drone separation (true positions)")
    ax.legend(loc="lower right", fontsize=8)
    return save(fig, out, "fig_separation.png")


def fig_drift(closed, opened, out):
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    for r, col, lab, ls in ((opened, C[1], "no correction (open loop)", "--"), (closed, C[0], "camera feedback (closed loop)", "-")):
        a = r.arr
        e = np.linalg.norm(a["truth"] - a["ref"], axis=2).max(axis=1)
        axs[0].plot(a["t"], e, color=col, lw=1.4, ls=ls, label=lab)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("flight time (s)")
    axs[0].set_ylabel("worst-drone position error (m, log scale)")
    axs[0].set_title("Drift correction on / off")
    axs[0].legend(fontsize=8, loc="center right")
    n = closed.arr["truth"].shape[1]
    arena = closed.cfg.arena
    for r, col, ls, lab in ((opened, C[1], "--", "open loop"), (closed, C[0], "-", "closed loop")):
        a = r.arr
        m = np.isin(a["phase"], ["pre_hold", "wave", "post_hold"])
        for i in range(n):
            axs[1].plot(a["truth"][m, i, 0], a["truth"][m, i, 1], color=col, ls=ls, lw=0.9, label=lab if i == 0 else None)
    axs[1].set_aspect("equal")
    axs[1].set_xlabel("x (m)")
    axs[1].set_ylabel("y (m)")
    axs[1].set_title("Plan-view paths")
    axs[1].legend(fontsize=8, loc="best")
    return save(fig, out, "fig_drift_correction.png")


def fig_localisation(r, out):
    a = r.arr
    n = a["truth"].shape[1]
    d = np.linalg.norm((a["est"] - a["truth"])[..., :2], axis=2)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for i in range(n):
        axs[0].plot(a["t"], d[:, i] * 100, color=C[i], lw=0.8, ls=DASH[i], label=f"drone {i}")
    axs[0].set_xlabel("flight time (s)")
    axs[0].set_ylabel("horizontal estimate error (cm)")
    axs[0].set_title("Localisation error vs simulation truth")
    axs[0].set_ylim(0, 7)
    axs[0].legend(ncol=4, fontsize=8, loc="upper center")
    axs[1].hist(d.ravel() * 100, bins=40, color=C[0])
    axs[1].set_xlabel("horizontal estimate error (cm)")
    axs[1].set_ylabel("control cycles")
    axs[1].set_title("Error distribution")
    return save(fig, out, "fig_localisation.png")


def fig_montecarlo(stats, out):
    # Tasks 1 and 2 use the same seeds and give identical tracking error (each drone has its own
    # controller and the altitude wave is the same), so one box is shown rather than two.
    d = stats["1"]["wave_rms_3d_cm"]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    bp = ax.boxplot([d], widths=0.4, patch_artist=True, showfliers=True)
    bp["boxes"][0].set(facecolor=C[0], alpha=0.35, edgecolor=INK)
    bp["medians"][0].set(color=INK, lw=1.4)
    rng = np.random.default_rng(0)
    ax.plot(1 + rng.uniform(-0.08, 0.08, len(d)), d, "o", ms=3.5, color=INK, alpha=0.6)
    ax.set_xticks([1], ["Task 1 and Task 2"])
    ax.set_ylabel("RMS 3D error during wave (cm)")
    ax.set_title(f"Repeatability over {len(d)} random seeds")
    return save(fig, out, "fig_repeatability.png")


def fig_faults(runs, out):
    names = list(runs)
    fig, axs = plt.subplots(len(names), 1, figsize=(7.4, 1.9 * len(names) + 0.9), sharex=False)
    axs = np.atleast_1d(axs)
    mode_col = {"NOMINAL": "#eeeeee", "HOLD": "#f2a600", "LAND": "#ec4647", "KILL": "#191919"}
    for ax, name in zip(axs, names):
        r = runs[name]
        a = r.arr
        n = a["truth"].shape[1]
        modes = a["mode"]
        start = 0
        for k in range(1, len(modes) + 1):
            if k == len(modes) or modes[k] != modes[start]:
                ax.axvspan(a["t"][start], a["t"][min(k, len(modes) - 1)], color=mode_col[modes[start]], alpha=0.45, lw=0)
                start = k
        for i in range(n):
            ax.plot(a["t"], a["truth"][:, i, 2], color=C[i], lw=1.1, ls=DASH[i])
        ax.set_ylabel("height (m)")
        ax.set_title(name, loc="left", fontsize=9)
        ax.set_xlim(0, max(a["t"][-1], 1))
        if modes[-1] == "KILL":
            ax.axvline(a["t"][-1], color=INK, lw=1.2)
            ax.text(0.985, 0.08, "motors cut here (log ends; the fall is not simulated)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.45) for c in mode_col.values()]
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(handles, [f"{k}" for k in mode_col], ncol=4, loc="lower center", fontsize=8,
               title="background = supervisor mode (lines = drone heights)", title_fontsize=8)
    return save(fig, out, "fig_fault_scenarios.png")


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    metrics = {"disclaimer": "SIMULATION RESULTS ONLY. The simulator is a model, not the real Pluto."}
    figs = []

    # 1. the two required tasks, nominal
    runs = {}
    for key, ftype, label in (("task1_line", "line", "Task 1: line + wave"), ("task2_circle", "circle", "Task 2: circle + wave")):
        cfg = cfg_for(ftype)
        r = run_simulation(cfg, seed=1)
        runs[label] = r
        metrics[key] = summarise(r, cfg.dt)
        r.controller.log.save_csv(os.path.join(out, f"{key}_flightlog.csv"))
        r.events.save(os.path.join(out, f"{key}_events.jsonl"))
        figs.append(fig_altitude(r, label + " - height of each drone", out, f"fig_{key}_heights.png"))
        figs.append(fig_plan_view(r, label + " - plan view", out, f"fig_{key}_planview.png"))
        figs.append(fig_wave_overlay(r, label + " - the wave passing along the drones", out, f"fig_{key}_wave.png"))
    figs.append(fig_separation(runs, out))
    figs.append(fig_localisation(runs["Task 2: circle + wave"], out))

    # 2. drift correction on/off
    cfg = cfg_for("circle")
    closed = runs["Task 2: circle + wave"]
    opened = run_simulation(cfg, closed_loop=False, safety=False, seed=1)
    metrics["drift_correction"] = {
        "closed_loop_wave_rms_3d_m": metrics["task2_circle"]["wave_tracking"]["rms_3d_m"],
        "open_loop_wave_rms_3d_m": summarise(opened, cfg.dt)["wave_tracking"]["rms_3d_m"],
        "open_loop_final_max_error_m": float(np.linalg.norm(opened.arr["truth"] - opened.arr["ref"], axis=2).max()),
    }
    figs.append(fig_drift(closed, opened, out))

    # 3. repeatability across seeds
    mc = {}
    for ftype, label in (("line", "1"), ("circle", "2")):
        rms, mx, sep_min, ok = [], [], [], 0
        for s in range(100, 100 + args.seeds):
            cfg = cfg_for(ftype)
            r = run_simulation(cfg, seed=s)
            m = summarise(r, cfg.dt)
            rms.append(100 * m["wave_tracking"]["rms_3d_m"])
            mx.append(100 * m["wave_tracking"]["max_3d_m"])
            sep_min.append(m["separation"]["min_separation_m"])
            ok += int(r.completed and m["events"]["error"] == 0)
        mc[label] = {"wave_rms_3d_cm": rms}
        metrics[f"repeatability_task{label}"] = {
            "seeds": args.seeds, "success_rate": ok / args.seeds,
            "wave_rms_3d_cm_mean": float(np.mean(rms)), "wave_rms_3d_cm_std": float(np.std(rms)),
            "wave_rms_3d_cm_worst": float(np.max(rms)), "wave_max_3d_cm_worst": float(np.max(mx)),
            "min_separation_m_worst": float(np.min(sep_min)),
        }
    figs.append(fig_montecarlo(mc, out))

    # 4. fault scenarios (circle formation)
    fault_defs = {
        "A. 0.4 s camera dropout on drone 1 (at t=12 s)": dict(faults=[{"type": "camera_blackout", "drone": 1, "t0": 12, "t1": 12.4}]),
        "B. 8 s camera loss on drone 1 (at t=12 s)": dict(faults=[{"type": "camera_blackout", "drone": 1, "t0": 12, "t1": 20}]),
        "C. Wi-Fi link to drone 2 lost for 8 s (at t=12 s)": dict(faults=[{"type": "comm_blackout", "drone": 2, "t0": 12, "t1": 20}]),
        "D. 3 s sideways disturbance on drone 0 (1 m/s^2)": dict(faults=[{"type": "push", "drone": 0, "t0": 10, "t1": 13, "acc": [1.0, 0.0, 0.0]}]),
        "E. Operator emergency stop at t=12 s": dict(estop_at=12.0),
    }
    fruns, fsum = {}, {}
    for name, kw in fault_defs.items():
        cfg = cfg_for("circle")
        r = run_simulation(cfg, seed=1, **kw)
        fruns[name] = r
        a = r.arr
        final_z = a["truth"][-1, :, 2]
        fsum[name] = {
            "modes_visited": sorted(set(map(str, a["mode"]))),
            "completed": bool(r.completed),
            "wave_rms_3d_m": summarise(r, cfg.dt)["wave_tracking"].get("rms_3d_m"),
            "final_max_height_m": float(final_z.max()),
            "events_error": [e["msg"] for e in r.events.events if e["level"] == "ERROR"][:6],
            "max_horizontal_excursion_from_slot_m": float(
                np.max(np.linalg.norm(a["truth"][..., :2] - r.plan.xy[None], axis=2))
            ),
        }
    metrics["fault_scenarios"] = fsum
    figs.append(fig_faults(fruns, out))

    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", len(figs), "figures and metrics.json to", out)
    print(json.dumps(metrics["drift_correction"], indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("repeatability")}, indent=1))


if __name__ == "__main__":
    main()
