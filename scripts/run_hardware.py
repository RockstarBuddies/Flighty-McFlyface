"""Fly the swarm on REAL Pluto drones (Airlink rig or the final demo).

    python scripts/run_hardware.py --config configs/hardware.yaml --dry-run     # everything except arming
    python scripts/run_hardware.py --config configs/hardware.yaml               # asks you to type ARM

NOT YET FLOWN ON REAL HARDWARE. Read README "First hardware session" first.

Operator controls (terminal): Ctrl-C once -> controlled landing of all drones;
Ctrl-C a second time -> EMERGENCY STOP, motors cut.
"""
import argparse
import os
import shutil
import signal
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from swarm.camera import CameraGrabber
from swarm.config import load_config
from swarm.hardware import PlutoAltitudeSource, PlutoDrone
from swarm.logging_utils import EventLog
from swarm.monitor import LiveMonitor
from swarm.session import ABORTED, DONE, WAIT_LOCALISATION, SwarmSession
from swarm.vision import ArucoTracker, CameraModel, CompositeSource, VisionPositionSource


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=time.strftime("results/hw_%Y%m%d_%H%M%S"))
    ap.add_argument("--dry-run", action="store_true", help="connect, localise, validate - never arm")
    ap.add_argument("--yes", action="store_true", help="skip the typed ARM confirmation (unattended Airlink runs)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(a.config, os.path.join(a.out, "config_used.yaml"))
    events = EventLog(echo=True)
    v = cfg.vision
    links, grabber = {}, None
    try:
        for spec in cfg.drones:
            d = PlutoDrone(spec.id, spec.ip, cfg.hardware.port, altitude_latency=cfg.hardware.altitude_latency)
            d.connect()
            links[spec.id] = d
        alt = PlutoAltitudeSource(links)
        cam = CameraModel.from_json(v.calibration_file)
        tracker = ArucoTracker(
            cam, {s.marker_id: s.id for s in cfg.drones}, v.dictionary, v.marker_height, v.min_marker_px,
            arena=(cfg.arena.x_min, cfg.arena.x_max, cfg.arena.y_min, cfg.arena.y_max),
        )
        grabber = CameraGrabber(v.source, v.camera_latency, v.frame_width, v.frame_height)
        grabber.start()
        source = CompositeSource(VisionPositionSource(tracker, grabber.get_new, alt.height_fn), alt)
        session = SwarmSession(cfg, links, source, events=events, localisation_timeout=15.0)
        if session.state == ABORTED:
            print("ABORT:", session.error)
            return 1
        print(session.preflight_report)
        while session.state == WAIT_LOCALISATION:
            session.step(time.monotonic())
            time.sleep(cfg.dt)
        if session.state == ABORTED:
            print("ABORT:", session.error)
            return 1
        if a.dry_run:
            print("DRY RUN COMPLETE: nothing was armed.")
            return 0
        if not a.yes and input("Area clear, props OK, kill switch ready? Type ARM to fly: ").strip() != "ARM":
            print("aborted, nothing armed")
            return 1

        presses = {"n": 0}
        signal.signal(signal.SIGINT, lambda s, f: presses.__setitem__("n", presses["n"] + 1))
        mon = LiveMonitor(print_hz=2.0, status_path=os.path.join(a.out, "live_status.jsonl"))
        session.request_start()
        handled = 0
        while session.state != DONE:
            t_next = time.monotonic() + cfg.dt
            if presses["n"] > handled:
                handled = presses["n"]
                session.request_land() if handled == 1 else session.request_estop()
            now = time.monotonic()
            session.step(now)
            if session.t_start is not None:
                mon.update(session.ctl, now - session.t_start)
            time.sleep(max(0.0, t_next - time.monotonic()))
        mon.close()
        arr = session.ctl.log.finalize()
        arr["t"] = arr["t"] - session.t_start
        session.ctl.log.save_csv(os.path.join(a.out, "flightlog.csv"))
        events.save(os.path.join(a.out, "events.jsonl"))
        print(f"flight finished. warnings={events.count('WARN')} errors={events.count('ERROR')}. logs in {a.out}/")
        print("NOTE: on hardware the log's 'true_*' columns are NaN; judge accuracy from the camera estimate (est_*).")
        return 0
    except (ConnectionError, FileNotFoundError) as e:
        print("ABORT:", e)
        return 1
    finally:
        if grabber:
            grabber.stop()
        for d in links.values():
            d.disconnect()


if __name__ == "__main__":
    sys.exit(main())
