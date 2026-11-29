"""Run a simulated flight.

    python scripts/run_sim.py --config configs/task1_line.yaml --replay results/line.gif
    python scripts/run_sim.py --formation circle --fault camera_blackout:1:12:15
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from swarm.config import load_config
from swarm.metrics import summarise
from swarm.monitor import LiveMonitor, render_replay
from swarm.simulate import run_simulation


def parse_fault(s):
    kind, drone, t0, t1 = s.split(":")
    return {"type": kind, "drone": int(drone), "t0": float(t0), "t1": float(t1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--formation", choices=["line", "circle"])
    ap.add_argument("--takeoff-mode", choices=["stick", "firmware"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--open-loop", action="store_true", help="disable drift correction (for comparison)")
    ap.add_argument("--fault", action="append", default=[], help="camera_blackout|comm_blackout:drone:t0:t1 (flight seconds)")
    ap.add_argument("--estop-at", type=float)
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--replay", help="write an animated GIF of the flight")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    ov = {}
    if a.formation:
        ov.setdefault("formation", {})["type"] = a.formation
    if a.takeoff_mode:
        ov.setdefault("timing", {})["takeoff_mode"] = a.takeoff_mode
    cfg = load_config(a.config, ov)
    os.makedirs(a.out, exist_ok=True)
    mon = LiveMonitor(print_hz=1.0, status_path=os.path.join(a.out, "live_status.jsonl"), echo=not a.quiet)
    r = run_simulation(
        cfg, closed_loop=not a.open_loop, safety=not a.open_loop, seed=a.seed,
        faults=[parse_fault(f) for f in a.fault], estop_at=a.estop_at, on_tick=lambda c, t: mon.update(c, t),
    )
    mon.close()
    r.controller.log.save_csv(os.path.join(a.out, "flightlog.csv"))
    r.events.save(os.path.join(a.out, "events.jsonl"))
    m = summarise(r, cfg.dt)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    wt = m["wave_tracking"]
    print("\n=== simulation summary (SIMULATION, not hardware) ===")
    print(f"completed={m['completed']}  duration={m['flight_duration_s']:.1f}s  warnings={m['events']['warn']}  errors={m['events']['error']}")
    if wt:
        print(f"wave tracking: rms {wt['rms_3d_m'] * 100:.1f} cm, max {wt['max_3d_m'] * 100:.1f} cm")
    print(f"min separation: {m['separation']['min_separation_m']:.2f} m")
    print(f"logs written to {a.out}/")
    if a.replay:
        print("replay:", render_replay(r.arr, r.plan, cfg, a.replay))


if __name__ == "__main__":
    main()
