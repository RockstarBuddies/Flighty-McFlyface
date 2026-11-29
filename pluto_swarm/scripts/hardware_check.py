"""Bench check for REAL drones. NEVER ARMS and never sends tilt/climb commands.

    python scripts/hardware_check.py --config configs/hardware.yaml [--camera]

Per drone: connects, listens to telemetry for a few seconds and reports the altitude message rate,
framing errors and the height reading; confirms the library's sender thread is alive. With
--camera: grabs frames, detects the markers and prints which drone ids were seen where.
Run this FIRST on the Airlink rig, with propellers off if you are physically present.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from swarm.config import load_config
from swarm.hardware import PlutoDrone


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--camera", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ok_all = True
    drones = []
    for spec in cfg.drones:
        d = PlutoDrone(spec.id, spec.ip, cfg.hardware.port, altitude_latency=cfg.hardware.altitude_latency)
        try:
            d.connect()
            drones.append(d)
            print(f"[drone {spec.id}] connected to {spec.ip}:{cfg.hardware.port}")
        except Exception as e:
            ok_all = False
            print(f"[drone {spec.id}] CONNECT FAILED ({spec.ip}): {e}")
    time.sleep(a.seconds)
    for d in drones:
        alive = d.link_alive()
        rate = d.alt_frames / a.seconds
        h = d.latest_height()
        bad = d.parser.frames_bad
        status = "OK" if alive and rate > 3 and h is not None else "PROBLEM"
        ok_all &= status == "OK"
        print(f"[drone {d.drone_id}] link_alive={alive}  altitude msgs/s={rate:.1f}  height={h}  bad frames={bad}  -> {status}")
    if a.camera:
        from swarm.camera import CameraGrabber
        from swarm.vision import ArucoTracker, CameraModel

        v = cfg.vision
        cam = CameraModel.from_json(v.calibration_file)
        tracker = ArucoTracker(cam, {s.marker_id: s.id for s in cfg.drones}, v.dictionary, v.marker_height, v.min_marker_px,
                               arena=(cfg.arena.x_min, cfg.arena.x_max, cfg.arena.y_min, cfg.arena.y_max))
        g = CameraGrabber(v.source, v.camera_latency, v.frame_width, v.frame_height)
        g.start()
        t0, n, last = time.monotonic(), 0, None
        while time.monotonic() - t0 < a.seconds:
            f = g.get_new()
            if f is not None:
                n += 1
                heights = {d.drone_id: (d.latest_height() or 0.0) for d in drones}
                last = tracker.detect(f[0], f[1], heights)
            time.sleep(0.005)
        g.stop()
        print(f"[camera] {n / a.seconds:.1f} frames/s")
        if last:
            ms, diag = last
            for m in ms:
                print(f"[camera] drone {m.drone_id} seen at x={m.x:.2f} y={m.y:.2f}")
            print(f"[camera] missing={diag.missing_drones} unknown ids={diag.unknown_ids} duplicates={diag.duplicate_ids} rejected={diag.rejected}")
            ok_all &= not diag.missing_drones
        else:
            ok_all = False
            print("[camera] no frames received")
    for d in drones:
        d.disconnect()
    print("\nBENCH CHECK", "PASSED" if ok_all else "FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
