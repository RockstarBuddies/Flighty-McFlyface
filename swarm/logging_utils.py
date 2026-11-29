"""Flight data and event logging."""
import csv
import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


class EventLog:
    LEVELS = ("INFO", "WARN", "ERROR")

    def __init__(self, echo: bool = False):
        self.events: List[dict] = []
        self.echo = echo

    def add(self, t: float, level: str, source: str, msg: str):
        ev = {"t": round(float(t), 3), "level": level, "source": source, "msg": msg}
        self.events.append(ev)
        if self.echo:
            print(f"[{ev['t']:7.2f}s] {level:5s} {source}: {msg}")

    def count(self, level: str) -> int:
        return sum(1 for e in self.events if e["level"] == level)

    def save(self, path: str):
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")


class FlightLog:
    """Row-per-control-cycle log. Arrays are (T, N, ...) after finalize()."""

    def __init__(self, n: int):
        self.n = n
        self._rows: List[dict] = []
        self.arr: dict = {}

    def add(self, t, plan_t, mode, phase, ref, est, est_vel, rc, age, blind, truth=None):
        self._rows.append(
            dict(
                t=t,
                plan_t=plan_t,
                mode=mode,
                phase=phase,
                ref=np.array(ref),
                est=np.array(est),
                est_vel=np.array(est_vel),
                rc=np.array(rc),
                age=np.array(age),
                blind=np.array(blind),
                truth=np.array(truth) if truth is not None else np.full((self.n, 3), np.nan),
            )
        )

    def finalize(self):
        r = self._rows
        self.arr = {
            "t": np.array([x["t"] for x in r]),
            "plan_t": np.array([x["plan_t"] for x in r]),
            "mode": np.array([x["mode"] for x in r]),
            "phase": np.array([x["phase"] for x in r]),
            "ref": np.stack([x["ref"] for x in r]),
            "est": np.stack([x["est"] for x in r]),
            "est_vel": np.stack([x["est_vel"] for x in r]),
            "rc": np.stack([x["rc"] for x in r]),
            "age": np.stack([x["age"] for x in r]),
            "blind": np.stack([x["blind"] for x in r]),
            "truth": np.stack([x["truth"] for x in r]),
        }
        return self.arr

    def save_csv(self, path: str):
        a = self.arr or self.finalize()
        n = self.n
        header = ["t", "plan_t", "mode", "phase"]
        for i in range(n):
            for k in ("ref_x", "ref_y", "ref_z", "est_x", "est_y", "est_z", "true_x", "true_y", "true_z",
                      "rc_roll", "rc_pitch", "rc_yaw", "rc_thr", "meas_age_s", "blind"):
                header.append(f"d{i}_{k}")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for k in range(len(a["t"])):
                row = [f"{a['t'][k]:.3f}", f"{a['plan_t'][k]:.3f}", a["mode"][k], a["phase"][k]]
                for i in range(n):
                    row += [f"{v:.4f}" for v in a["ref"][k, i]]
                    row += [f"{v:.4f}" for v in a["est"][k, i]]
                    row += [f"{v:.4f}" for v in a["truth"][k, i]]
                    row += [int(v) for v in a["rc"][k, i]]
                    row += [f"{min(a['age'][k, i], 99.0):.3f}", int(a["blind"][k, i])]
                w.writerow(row)


def load_flightlog_csv(path: str) -> dict:
    """Inverse of FlightLog.save_csv -> the same array dict that FlightLog.finalize() returns
    (est_vel is not stored in the CSV and is returned as NaN)."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = list(rd)
    n = max(int(c.split("_")[0][1:]) for c in header if c.startswith("d") and "_" in c) + 1
    col = {c: k for k, c in enumerate(header)}
    T = len(rows)
    arr = {
        "t": np.array([float(r[col["t"]]) for r in rows]),
        "plan_t": np.array([float(r[col["plan_t"]]) for r in rows]),
        "mode": np.array([r[col["mode"]] for r in rows]),
        "phase": np.array([r[col["phase"]] for r in rows]),
    }
    def block(prefix, comps, cast=float):
        out = np.zeros((T, n, len(comps)))
        for i in range(n):
            for j, c in enumerate(comps):
                k = col[f"d{i}_{prefix}{c}"]
                out[:, i, j] = [cast(r[k]) for r in rows]
        return out
    arr["ref"] = block("ref_", "xyz")
    arr["est"] = block("est_", "xyz")
    arr["truth"] = block("true_", "xyz")
    arr["rc"] = np.stack([np.array([[float(r[col[f"d{i}_rc_{c}"]]) for c in ("roll", "pitch", "yaw", "thr")] for i in range(n)]) for r in rows]).astype(int)
    arr["age"] = np.array([[float(r[col[f"d{i}_meas_age_s"]]) for i in range(n)] for r in rows])
    arr["blind"] = np.array([[int(r[col[f"d{i}_blind"]]) for i in range(n)] for r in rows]).astype(bool)
    arr["est_vel"] = np.full((T, n, 3), np.nan)
    return arr
