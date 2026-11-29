"""Compute the report metrics from a flight log (simulation OR hardware).

    python scripts/analyse_log.py --config configs/hardware.yaml --log results/hw_.../flightlog.csv \
        --label "Task 2 circle, Airlink run 3" --out results/hardware/task2_run3.json

On hardware there is no independent ground truth: tracking error is measured between the plan and the
camera ESTIMATE, so it includes localisation error. The output says so.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from swarm.config import load_config
from swarm.logging_utils import load_flightlog_csv
from swarm.metrics import summarise_arrays
from swarm.trajectory import SwarmPlan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use", choices=["auto", "truth", "est"], default="auto")
    a = ap.parse_args()
    cfg = load_config(a.config)
    arr = load_flightlog_csv(a.log)
    use = a.use
    if use == "auto":
        use = "est" if np.isnan(arr["truth"]).all() else "truth"
    m = summarise_arrays(arr, cfg, SwarmPlan(cfg), cfg.dt, None, use)
    m["label"], m["log"], m["formation"] = a.label, a.log, cfg.formation.type
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(m, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    wt = m["wave_tracking"]
    print(f"[{m['position_source']}]")
    if wt:
        print(f"wave tracking rms {wt['rms_3d_m'] * 100:.1f} cm  p95 {wt['p95_3d_m'] * 100:.1f} cm  max {wt['max_3d_m'] * 100:.1f} cm")
    print(f"min separation {m['separation']['min_separation_m']:.2f} m; wrote {a.out}")


if __name__ == "__main__":
    main()
