# Pluto Swarm: line and circle formations with a wave, on four Pluto drones

Software for the Inter IIT Tech Meet 15.0 / Drona Aviation swarm problem: four Pluto drones fly a
**line with a wave** (Task 1) and a **circle with a wave** (Task 2), tracked by an overhead camera, with
closed-loop drift correction, pre-flight checks, a safety supervisor, live monitoring and logging.
The same controller code runs in simulation and on real drones; only two small objects change.

## What has and has not been verified (read this first)

| Part | Status | How it was checked |
|---|---|---|
| Formations, wave trajectories, pre-flight validation | **Verified in simulation** | unit tests + 20-seed simulation runs |
| Drift-correction loop, estimator, safety supervisor | **Verified in simulation only** | tests + fault-injection scenarios |
| Camera pipeline (ArUco, calibration, height-aware geometry) | **Verified on synthetic images only** | tests; never seen a real camera or real lighting |
| Pluto adapter (`swarm/hardware.py`) | **Verified against the real `plutocontrol` 2.0.0 library talking to a local fake drone over TCP** | `tests/test_real_library.py`; never touched a real drone |
| Real drone flight | **NOT DONE** | no hardware was available |
| Docker image | **NOT BUILT** (no Docker daemon where this was written) | build it and run the smoke test first |
| ROS 2 node (`ros2_ws/`) | **NOT RUN** (compiled only) | thin wrapper over tested code |

All performance numbers in `results/` and in the reports are **simulation** numbers. The simulator is a model
written from assumptions, not a measured Pluto. Expect real-flight numbers to be worse until the controller is retuned.

## Quick start (simulation, no hardware needed)

```bash
pip install -r requirements.txt            # Python >= 3.8; tested on 3.13
python -m pytest -q tests                  # 90 tests, ~45 s
python scripts/run_sim.py --config configs/task1_line.yaml --replay results/line.gif
python scripts/run_sim.py --config configs/task2_circle.yaml --fault camera_blackout:1:12:15
python scripts/run_experiments.py --out results      # every graph and number used in the reports
python scripts/build_reports.py                      # writes reports/technical_report.pdf and performance_report.pdf (needs: pip install reportlab)
```

Useful options of `run_sim.py`: `--takeoff-mode firmware`, `--open-loop` (no drift correction, for comparison),
`--fault camera_blackout|comm_blackout:<drone>:<t0>:<t1>`, `--estop-at <s>`, `--seed N`.

## How it works

```
                 +------------------- SwarmSession (swarm/session.py) -------------------+
                 |  preflight -> wait for localisation -> identity check -> READY -> FLY   |
                 |                                                                         |
  EYES           |   SwarmController (swarm/runner.py), one cycle at 30 Hz:               |        HANDS
  PositionSource |   measurements -> DroneEstimator (Kalman, gating, latency) ->          |  DroneInterface
  ---------------+-> SafetyMonitor (HOLD / LAND / KILL) -> plan clock -> per-drone PID -> +--------------
  SimPositionSource  SwarmPlan.sample(t): all drones follow ONE shared clock               |  SimDroneLink
  VisionPosition +   (formation slot + delayed wave)                                       |  PlutoDrone
   PlutoAltitude |                                                                         |
                 +-------------------------------------------------------------------------+
```

| File | Role |
|---|---|
| `swarm/config.py` | every setting (arena, drones, wave, limits, gains, safety thresholds, vision, hardware) |
| `swarm/formations.py`, `trajectory.py` | line/circle slots; wave = the same sinusoid delayed `i x delay` for drone `i` on one clock |
| `swarm/validation.py` | pre-flight: separation, arena bounds, height, speed, acceleration, duplicate IPs/markers |
| `swarm/estimator.py` | per-axis constant-velocity Kalman filter; rejects NaN/outside-arena/stale/outlier readings; latency-compensated |
| `swarm/control.py` | position -> velocity -> acceleration -> stick values (1000-2000), anti-windup, altitude loop |
| `swarm/safety.py` | NOMINAL / HOLD / LAND / KILL supervisor (stale data, separation, deviation, geofence, link loss, e-stop) |
| `swarm/runner.py` | the control cycle; firmware or stick takeoff; controlled landing |
| `swarm/sim.py`, `simulate.py` | Pluto-like simulator: lag, drag, per-drone push, gusts, camera noise/dropouts/outliers/latency, command latency |
| `swarm/vision.py`, `camera.py` | ArUco tracking, camera pose from floor markers, height-aware pixel-to-arena mapping |
| `swarm/hardware.py` | `PlutoDrone` (wraps `plutocontrol`), MSP telemetry parser, altitude source |
| `swarm/monitor.py` | live console/JSON status; animated replay |
| `swarm/metrics.py` | accuracy, shape, synchronisation, separation, localisation metrics |
| `ros2_ws/` | optional ROS 2 Humble wrapper (`/swarm/status`, `/drone_N/estimate`, `/drone_N/target`, `/swarm/start`, `/swarm/land`, `/swarm/estop`) |

**The wave.** The brief does not define it, so this is an assumption: an **altitude wave**. Drone `i` follows
`z_i(t) = z_hover + A * env(t) * sin(2 pi (t - t0 - i*delay) / T)`, default `A = 0.3 m`, `T = 4 s`, `delay = T/N`, 3 cycles.
The plan-view shape therefore never changes, so the line stays straight and the circle stays round. A `lateral` wave
(sideways for the line, radial for the circle) is also implemented (`wave.kind: lateral`). **Confirm with the organisers.**

**Safety behaviour.**
camera data stale 0.25 s -> that drone hovers on neutral sticks and the plan clock pauses (HOLD); resumes automatically
after 0.5 s of good data. Data missing 1.5 s, link lost, geofence breach, HOLD not clearing in 8 s, separation below 0.30 m
for 3 s, or deviation above 0.8 m for 2.5 s -> controlled landing of the whole swarm (LAND, latched). Operator
emergency stop -> motors cut (KILL). Nothing arms unless pre-flight validation passes and every drone is seen within
0.3 m of its own slot (catches swapped IPs / marker ids).

## Real hardware

### Set-up
1. `pip install -r requirements.txt`; drones in station mode on the shared router with static IPs; fill `configs/hardware.yaml`
   (start from `configs/hardware_example.yaml`; **every value marked CHANGE is a placeholder**).
2. Marker ids must exist in the dictionary (`DICT_4X4_50`: ids 0-49). Drones use ids 0-3, floor reference markers 20-29.
   Use a marker large enough to be at least ~40 px wide at the highest flying height (the code rejects < 14 px).
   The camera must see the **whole arena at the highest flying height**, including near the walls.
3. Lens calibration (once): `python scripts/calibrate_camera.py intrinsics --images "calib/*.jpg" --pattern 9x6 --square 0.025`
4. Pose calibration (whenever the camera moves): photograph the empty arena with the printed floor markers at surveyed
   positions: `python scripts/calibrate_camera.py pose --config configs/hardware.yaml --intrinsics configs/intrinsics.json --capture`.
   It prints `CALIBRATION OK` only if reprojection < 1.5 px and reference error < 2 cm. Do not fly otherwise.
5. Bench check (never arms): `python scripts/hardware_check.py --config configs/hardware.yaml --camera`
6. Dry run (everything except arming): `python scripts/run_hardware.py --config configs/hardware.yaml --dry-run`
7. Fly: `python scripts/run_hardware.py --config configs/hardware.yaml` (type `ARM` to confirm). **Ctrl-C once = controlled landing; twice = motors cut.**
8. Analyse: `python scripts/analyse_log.py --config configs/hardware.yaml --log results/hw_*/flightlog.csv --out results/hardware/run1.json`
   (hardware accuracy is measured against the camera estimate, so it includes localisation error; the reports say so).

### First hardware session: things only a real drone can tell you
The simulator shares the controller's own stick-direction and tilt assumptions, so **it cannot catch a wrong mapping**
(deliberately flipping one sign in the controller left every simulation test passing). Check on the bench/with
low, short hops, in this order:
1. **Stick directions and the arena frame.** Does pitch-forward move the drone toward +x in the camera frame, roll-right toward +y?
   The drone's heading must match the arena axes; otherwise adjust `control.pitch_sign`, `roll_sign` or rotate the marker.
2. **Takeoff.** Try `timing.takeoff_mode: firmware` (uses the drone's own auto-takeoff; the library's `take_off()`), and
   `stick` only if you have confirmed that a throttle stick above 1500 lifts a Pluto off the floor.
3. **Throttle semantics.** The library treats 1500 as hold height, 1800 climb, 1300 descend. Measure the real climb rate
   at e.g. 1600 and set `control.max_climb`; measure tilt per stick offset and set `control.max_tilt_deg`.
4. **Latencies.** Measure camera latency and altitude-telemetry latency; set `vision.camera_latency`, `hardware.altitude_latency`.
5. **Altitude sensor quality** (noise, drift near the floor). The estimator assumes about 3 cm noise.
6. **What the firmware does when the Wi-Fi link drops.** In simulation a drone that loses its link keeps its last stick command and can
   drift out of the arena (scenario C in the performance report). The real behaviour decides how risky link loss is. Ask Drona.
7. Retune `control.kp_*`, `kv_xy`, `ki_*` from real step responses; start with the gentler wave in `hardware_example.yaml`.

### Airlink workflow
Build the image, smoke-test it, then give Drona the image and your config:
```bash
docker build -t pluto-swarm .
docker run --rm pluto-swarm                       # runs a simulation as a smoke test
docker run --rm --network host -v $PWD/configs:/app/configs -v $PWD/results:/app/results --device /dev/video0 \
    pluto-swarm python3 scripts/run_hardware.py --config configs/hardware.yaml --dry-run
```
Tell Drona at least one working day before a slot: camera calibration/positioning needs, extra dependencies, the config file.

### ROS 2 (optional)
`ros2 launch pluto_swarm_ros swarm.launch.py config:=/app/configs/task2_circle.yaml mode:=sim`, then
`ros2 service call /swarm/start std_srvs/srv/Trigger`. Untested; see the note at the top of `swarm_node.py`.

## Open questions for the organisers
1. What is "the wave" (axis, amplitude, period, direction of travel)? Implemented here as an altitude wave.
2. Arena size, maximum flying height, minimum allowed separation, any no-fly margins.
3. How is "formation accuracy" scored (against what reference, in which frame, sampled how)?
4. Which camera, resolution, markers and positioning tools will the Airlink rig provide? (Assumed: one overhead camera, ArUco markers.)
5. Firmware behaviour on link loss; is auto-takeoff `take_off()` the intended way to launch?
6. Are drone IPs fixed, and is the final demo in person on Drona's drones with the same rig?

## Known limitations
* Everything quantitative is simulated. The Pluto's real dynamics, latencies and noise are unknown.
* One overhead camera: position error grows with height error (a 10 cm altitude error 1.1 m off-axis costs about 6 cm in x/y; see `tests/test_vision.py`).
* No lighting/motion-blur/occlusion handling beyond rejecting missing, duplicate, tiny or implausible detections.
* Collision *avoidance* is not implemented: separation is checked in the plan and monitored in flight (hold/land), not actively re-planned.
* Loss of the Wi-Fi link to a drone cannot be handled from our side beyond landing the others and flagging it.
* The altitude-wave definition, arena size and camera set-up are assumptions.

## Tests
`python -m pytest -q tests`: formation geometry, wave delay and smoothness, pre-flight rejection of unsafe plans, estimator
gating/latency, controller signs/saturation/anti-windup, end-to-end flights (both tasks, 3-10 drones, many seeds),
fault scenarios (camera dropout/loss, link loss, disturbance, e-stop, failed takeoff), swapped-drone detection, vision geometry
on synthetic images, lens calibration on synthetic checkerboards, the adapter against the fake and the real `plutocontrol`
library, the session state machine, monitoring and log round trips.
