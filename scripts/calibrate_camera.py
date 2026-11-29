"""Camera calibration in two steps.

1) Lens (once per camera/lens/resolution). Take 15-25 photos of a printed chessboard in different
   positions and tilts, covering the whole image:
       python scripts/calibrate_camera.py intrinsics --images "calib/*.jpg" --pattern 9x6 --square 0.025 --out configs/intrinsics.json

2) Pose (every time the camera is moved). Photograph the EMPTY arena with the printed floor markers
   (ids and positions from `vision.floor_markers` in the config):
       python scripts/calibrate_camera.py pose --config configs/hardware.yaml --intrinsics configs/intrinsics.json --image arena.jpg
   (or --capture to grab a frame from the configured camera). Writes vision.calibration_file.
   Check the printed errors: reprojection < ~1 px and reference error < ~1 cm. If not, do not fly.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2
import numpy as np

from swarm.config import load_config
from swarm.vision import calibrate_from_floor_markers, calibrate_intrinsics


def cmd_intrinsics(a):
    cols, rows = (int(v) for v in a.pattern.lower().split("x"))
    imgs = [cv2.imread(p) for p in sorted(glob.glob(a.images))]
    imgs = [i for i in imgs if i is not None]
    K, dist, rms, used = calibrate_intrinsics(imgs, (cols, rows), a.square)
    with open(a.out, "w") as f:
        json.dump({"K": K.tolist(), "dist": dist.tolist(), "rms_px": rms, "views": used}, f, indent=2)
    print(f"views used: {used}/{len(imgs)}   reprojection rms: {rms:.2f} px   (good: < 0.7 px)")
    print("wrote", a.out)
    return 0 if rms < 1.0 else 2


def cmd_pose(a):
    cfg = load_config(a.config)
    v = cfg.vision
    with open(a.intrinsics) as f:
        d = json.load(f)
    K, dist = np.array(d["K"]), np.array(d["dist"])
    if a.image:
        img = cv2.imread(a.image)
    else:
        cap = cv2.VideoCapture(int(v.source) if str(v.source).isdigit() else v.source)
        for _ in range(10):  # let auto-exposure settle
            ok, img = cap.read()
        cap.release()
        if not ok:
            print("could not capture a frame")
            return 1
    markers = {int(k): tuple(val) for k, val in v.floor_markers.items()}
    cam = calibrate_from_floor_markers(img, K, dist, markers, v.dictionary)
    cam.to_json(v.calibration_file)
    c = cam.centre
    print(f"camera position in arena frame: x={c[0]:.2f} y={c[1]:.2f} height={c[2]:.2f} m")
    print(f"reprojection error: {cam.reproj_rms_px:.2f} px   reference-point error: {cam.ref_rms_m * 100:.2f} cm")
    print("wrote", v.calibration_file)
    ok = cam.reproj_rms_px < 1.5 and cam.ref_rms_m < 0.02
    print("CALIBRATION", "OK" if ok else "NOT GOOD ENOUGH - do not fly; fix marker positions/lighting and repeat")
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("intrinsics")
    p.add_argument("--images", required=True)
    p.add_argument("--pattern", default="9x6")
    p.add_argument("--square", type=float, required=True)
    p.add_argument("--out", default="configs/intrinsics.json")
    p.set_defaults(fn=cmd_intrinsics)
    p = sub.add_parser("pose")
    p.add_argument("--config", required=True)
    p.add_argument("--intrinsics", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--capture", action="store_true")
    p.set_defaults(fn=cmd_pose)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
