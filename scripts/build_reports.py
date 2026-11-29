"""Builds the two PDF reports from results/metrics.json and the figures in results/.

    python scripts/build_reports.py [--results results] [--out reports]

Technical report  (limit 25 pages excluding cover and references)
Performance report (limit 10 pages)
Simulation and hardware results are kept in separate parts. Hardware numbers are read from
results/hardware/*.json (written by scripts/analyse_log.py); if none exist, that part says PENDING.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_common import (B, P, PageBreak, Spacer, architecture_diagram, build_pdf, figure, notice, safety_diagram,
                           table)

TESTS = [  # collected test counts (python -m pytest --collect-only -q tests)
    ("tests/test_core.py", 25, "formation geometry, wave delay and smoothness, pre-flight rejection of unsafe plans, estimator gating and latency, controller signs, saturation and anti-windup"),
    ("tests/test_simulation.py", 24, "end-to-end flights (both tasks, several drone counts and seeds), fault scenarios, swapped-drone detection, firmware takeoff"),
    ("tests/test_vision.py", 16, "camera geometry, ArUco detection and calibration on synthetic images"),
    ("tests/test_hardware_adapter.py", 14, "MSP parser, PlutoDrone against a fake library"),
    ("tests/test_session.py", 6, "operator state machine (wait, ready, fly, abort), monitoring and log round trip"),
    ("tests/test_real_library.py", 5, "PlutoDrone driving the real plutocontrol 2.0.0 against a local TCP fake drone"),
]


def cm_(x, d=1):
    return f"{100 * x:.{d}f}"


def cover(title, subtitle, status):
    return [Spacer(1, 6 * 28), P("Inter IIT Tech Meet 15.0 · Drona Aviation problem statement", "subtitle"), P(title, "title"),
            P(subtitle, "subtitle"), Spacer(1, 20), P("Team: <b>(fill in team name and members)</b>", "subtitle"),
            P("Date: (fill in at submission; deadline 5 December 2026)", "subtitle"), Spacer(1, 30), notice(status), PageBreak()]


STATUS = ("<b>Status of this document.</b> All quantitative results are from <b>simulation</b>. The simulator is a model written "
          "from assumptions; it is not a measured Pluto. No real drone, camera, Docker image or ROS 2 node had been run when this "
          "was written. Every place where hardware evidence is still needed is marked <b>PENDING</b>.")


def load_hw(results):
    out = {}
    for p in sorted(glob.glob(os.path.join(results, "hardware", "*.json"))):
        try:
            out[os.path.basename(p)] = json.load(open(p))
        except Exception:
            pass
    return out


# ------------------------------------------------------------------------------------------- technical
def technical(res, m, out, imgs):
    t1, t2 = m["task1_line"], m["task2_circle"]
    s = cover("Technical Report", "Four Pluto drones: line and circle formations with a wave, camera localisation and drift correction", STATUS)
    s += [P("1. Overview and status", "h1"),
          P("The software flies four Pluto drones in a line (Task 1) and in a circle (Task 2) while each drone performs a wave, using an "
            "overhead camera for position and a closed control loop to correct drift. The same controller code runs in a simulator and on "
            "real drones; only two small objects change (where positions come from, and where commands go)."),
          table([["Part", "Status", "Evidence"],
                 ["Formations, wave, pre-flight validation", "Verified in simulation", "unit tests; 20-seed simulation"],
                 ["Estimator, controller, safety supervisor", "Verified in simulation only", "tests; fault-injection scenarios"],
                 ["Vision (ArUco, calibration, height-aware geometry)", "Verified on synthetic images only", "never seen a real camera or lighting"],
                 ["Pluto adapter", "Verified against the real plutocontrol 2.0.0 over a local fake drone", "tests/test_real_library.py"],
                 ["Real drone flight", "<b>PENDING</b>", "needs Airlink / hardware"],
                 ["Docker image", "<b>NOT BUILT</b> (no Docker daemon available when written)", "build and smoke-test first"],
                 ["ROS 2 wrapper", "<b>NOT RUN</b> (compiled only)", "thin wrapper over tested code"]],
                [5.6, 6.0, 5.0]), Spacer(1, 6),
          P("2. Assumptions (to be confirmed with the organisers)", "h1"),
          P("The brief leaves several things open. Each assumption below is a configuration value, so it can be changed without code changes."),
          ] + B(["<b>The wave.</b> Not defined in the brief. Implemented as an <i>altitude wave</i>: drone i follows "
                 "z<sub>i</sub>(t) = z<sub>hover</sub> + A·env(t)·sin(2π(t − t<sub>0</sub> − i·delay)/T), A = 0.3 m, T = 4 s, delay = T/N, 3 cycles, "
                 "with a 2 s smooth ramp in and out. A lateral wave is also implemented (<font name='DVM'>wave.kind: lateral</font>).",
                 "<b>Arena, height, separation.</b> Not given. Defaults: 3 m × 3 m arena, 2 m ceiling, formation centred at (1.5, 1.5), hover height 1.0 m, "
                 "minimum planned separation 0.35 m and a hold at 0.30 m in flight.",
                 "<b>Camera.</b> One overhead camera, ArUco markers (DICT_4X4_50) on the drones, floor reference markers for camera pose.",
                 "<b>Takeoff.</b> Either the drone's own auto-takeoff (<font name='DVM'>take_off()</font>) or a throttle climb. Which one works on a real Pluto is untested.",
                 "<b>Scoring.</b> How formation accuracy is measured by the judges is unknown; we report several measures."]) + [
          P("3. Architecture", "h1"),
          P("The design separates three roles. <b>Eyes</b> (<font name='DVM'>PositionSource</font>) turn camera images and altitude telemetry into "
            "position measurements. The <b>brain</b> (<font name='DVM'>SwarmSession / SwarmController</font>) runs at 30 Hz: it filters measurements, "
            "checks safety, advances one shared plan clock and computes commands. The <b>hands</b> (<font name='DVM'>DroneInterface</font>) send "
            "stick values to simulated or real drones. Because the brain only sees these interfaces, the simulated and real flights use identical control code."),
          figure(imgs["arch"], 16.2, "Figure 1. System architecture. Grey boxes are the simulation versions of the eyes and hands."),
          P("<b>Operator workflow</b> (<font name='DVM'>SwarmSession</font>): pre-flight validation, wait until every drone is localised, identity check "
            "(each drone must be seen within 0.3 m of its own slot, which catches swapped IPs or marker ids), READY, operator start, FLYING, DONE or ABORTED. "
            "Nothing arms until validation and the identity check pass."),
          P("4. Formation and trajectory", "h1"),
          P("<b>Line.</b> N drones evenly spaced (0.6 m by default) along y, centred on the arena centre. <b>Circle.</b> N drones evenly on a circle; the "
            "radius (0.6 m in the shipped config) is grown automatically if the chord between neighbours 2R·sin(π/N) would be shorter than the minimum chord."),
          P("<b>One shared clock.</b> Every drone samples the same plan <font name='DVM'>SwarmPlan.sample(t)</font>. The wave is the same sinusoid for every drone, "
            "delayed by i·delay, so neighbouring drones are a fixed time apart by construction; synchronisation cannot drift as long as the clock is shared. "
            "If the safety supervisor holds the swarm, the plan clock pauses so the formation does not tear apart."),
          table([["Phase", "Default duration", "What happens"],
                 ["takeoff", "5 s", "rise from the ground to hover height at the slot"],
                 ["pre_hold", "2 s", "settle"],
                 ["wave", "3 cycles × 4 s + ramps", "altitude wave with 1 s delay between neighbours"],
                 ["post_hold", "2 s", "settle"],
                 ["landing", "5 s", "controlled descent at the slot"]], [3, 4.5, 9.1]), Spacer(1, 4),
          P("5. Pre-flight validation", "h1"),
          P("Before arming, the whole plan is sampled and checked: pairwise separation (at least 0.35 m), arena bounds with a 0.25 m margin, maximum height, "
            "speed (1.0 m/s) and acceleration (2.0 m/s²) limits, duplicate IP addresses and marker ids, and ramp sanity. A failure raises "
            "<font name='DVM'>PreflightError</font> with a readable report and the session refuses to start. Tests confirm that unsafe plans (too close, outside "
            "the arena, too fast) are rejected."),
          P("6. Vision localisation", "h1"),
          P("<b>Detection.</b> ArUco markers (DICT_4X4_50). Drones use ids 0–3, floor reference markers ids 20–29. The tracker discards unknown ids, duplicates, "
            "markers smaller than 14 px and implausible jumps, and reports missing drones so the safety supervisor can react."),
          P("<b>Calibration.</b> Lens intrinsics from a chessboard (Zhang's method). Camera pose from floor markers at surveyed positions with solvePnP. "
            "The calibration tool prints OK only if the reprojection error is below 1.5 px and the reference error below 2 cm."),
          P("<b>Height-aware mapping.</b> A pixel defines a viewing ray, not a point. The drone flies above the floor, so the ray is intersected with the "
            "horizontal plane at the drone's current height (from its altimeter). Ignoring height would put the drone in the wrong place by an amount that "
            "grows with distance from the optical axis: in our geometry a 10 cm height error 1.1 m off-axis costs about 6 cm in x and y. "
            "This is why altitude telemetry is part of the localisation, not only of the control."),
          P("<b>Estimator.</b> One constant-velocity Kalman filter per axis per drone, fed by the camera (x, y; noise 1.2 cm) and altitude (z; 3 cm). "
            "Camera latency is handled by treating a measurement of age a as an observation of x(t) − v·a. It rejects NaN, outside-arena, stale, out-of-order readings "
            "and outliers (gate max(4σ, 0.10 m); after 6 consecutive rejects it re-initialises, in case the filter itself was wrong)."),
          P("7. Control and drift correction", "h1"),
          P("The controller is a cascade for each drone and axis: position error → velocity command (k<sub>p</sub> = 1.2, clipped to 0.8 m/s) → acceleration "
            "(k<sub>v</sub> = 1.8, integral k<sub>i</sub> = 0.9 with anti-windup, plus drag feed-forward) → tilt angle (limit 12°) → roll and pitch stick values "
            "(1000–2000). Altitude: velocity command = reference velocity + 3.0·error plus an integral (0.25), mapped to throttle with a 1.0 m/s maximum climb rate. "
            "The reference includes the wave's own velocity, so the controller leads the wave instead of lagging behind it."),
          P("<b>Drift correction</b> is the position feedback itself: the camera-based estimate is compared with the plan every cycle, so a constant push or a "
            "slow drift is removed by the integral term. The comparison in Section 2 of the performance report shows what happens without it."),
          P("8. Safety", "h1"),
          figure(imgs["safety"], 15.5, "Figure 2. Safety supervisor states and transitions (default thresholds from the configuration)."),
          ] + B(["<b>HOLD</b> (recoverable): camera data older than 0.25 s, separation below 0.30 m, or deviation above 0.5 m. Held drones hover on neutral "
                 "sticks and the plan clock pauses. Normal operation resumes after 0.5 s of clear conditions.",
                 "<b>LAND</b> (latched): data lost for more than 1.5 s, link lost (10 consecutive send failures), geofence breach, HOLD lasting more than 8 s, "
                 "separation below 0.30 m for 3 s, or deviation above 0.8 m for 2.5 s. All drones descend at 0.3 m/s; a drone that cannot be seen or reached "
                 "gets the firmware land command at once.",
                 "<b>KILL</b> (latched): operator emergency stop cuts the motors. In the console tool, Ctrl-C once lands, twice cuts the motors.",
                 "<b>Link health.</b> The plutocontrol writer thread has no error handling and dies silently when Wi-Fi drops while the library still reports "
                 "connected. The adapter therefore checks that the thread is alive before every send."]) + [
          P("9. Simulation", "h1"),
          P("The simulator models, per drone: first-order tilt response with lag, aerodynamic drag, a constant per-drone push (frame imbalance), Ornstein–Uhlenbeck wind "
            "gusts, altitude-hold bias, and command latency. The sensing model includes camera noise, dropouts, occasional outliers, latency and jitter, and altitude "
            "noise, bias and latency. Results are in the performance report. <b>Limitation:</b> the simulator uses the controller's own stick-direction and tilt "
            "assumptions, so it cannot detect a wrong sign or mapping. We confirmed this by deliberately flipping one sign in the controller: all simulation tests "
            "still passed. These must be checked on a real drone (Section 10)."),
          P("10. Hardware integration", "h1"),
          P("<b>Pluto library facts</b> (read from plutocontrol 2.0.0 and exercised against a local fake drone): the library resends RC channels at about 45 Hz from a writer "
            "thread; channel order is roll, pitch, throttle, yaw, AUX1–4; arm sets throttle 1000 and AUX4 1500, disarm sets AUX4 1200; <font name='DVM'>take_off()</font> and "
            "<font name='DVM'>land()</font> are firmware commands; altitude is MSP command 109 (int32 height in cm, int16 vario). Library getters print and block, so the "
            "control loop uses its own reader thread and MSP parser instead."),
          P("<b>First hardware session checklist</b> (things only a real drone can tell us):"),
          ] + B(["Stick directions versus the camera frame (pitch-forward → +x? roll-right → +y?). Adjust <font name='DVM'>control.pitch_sign / roll_sign</font> if not.",
                 "Takeoff method: try firmware auto-takeoff first; use stick takeoff only after confirming a throttle above 1500 lifts the drone.",
                 "Real climb rate versus throttle, tilt versus stick offset, camera latency, altitude telemetry latency and noise.",
                 "What the firmware does when the Wi-Fi link drops. In simulation a drone that loses its link keeps its last stick command and can leave the arena (scenario C).",
                 "Retune gains from real step responses; start with the gentler wave in <font name='DVM'>hardware_example.yaml</font>."]) + [
          P("<b>Airlink / Docker.</b> The Dockerfile is based on <font name='DVM'>ros:humble-ros-base</font>. It has <b>not been built</b>. Build and run the smoke test "
            "(<font name='DVM'>docker run --rm pluto-swarm</font>, which runs a simulation) before submitting. Tell Drona at least one working day before a slot "
            "what the rig needs (camera calibration, dependencies, the config file)."),
          P("11. Testing", "h1"),
          table([["File", "Tests", "What it covers"]] + [[a, b, c] for a, b, c in TESTS] + [["<b>Total</b>", f"<b>{sum(x[1] for x in TESTS)}</b>", "collected with pytest; all passed at the last full run"]],
                [4.6, 1.3, 10.7]), Spacer(1, 4),
          P("<b>What the tests cannot show.</b> They show internal consistency and robustness to the modelled faults. They do not show that the model matches a real Pluto, "
            "that stick signs are right, that the camera works under real lighting, or that the Docker image builds."),
          P("12. Limitations", "h1"),
          ] + B(["Everything quantitative is simulated; real dynamics, latencies and noise are unknown. Expect worse numbers until retuned.",
                 "One overhead camera: position error grows with height error and with distance from the optical axis.",
                 "No handling of motion blur, strong reflections or occlusion beyond rejecting missing, duplicate, tiny or implausible detections.",
                 "Collision <i>avoidance</i> is not implemented. Separation is checked in the plan and monitored in flight (hold, then land), not re-planned.",
                 "Loss of the Wi-Fi link to one drone cannot be handled from our side beyond landing the others and flagging it.",
                 "The wave definition, arena size and camera set-up are assumptions."]) + [
          P("Appendix A. Reproduction", "h1"),
          P("pip install -r requirements.txt", "code"),
          P("python -m pytest -q tests", "code"),
          P("python scripts/run_sim.py --config configs/task1_line.yaml --replay results/line.gif", "code"),
          P("python scripts/run_sim.py --config configs/task2_circle.yaml --fault camera_blackout:1:12:15", "code"),
          P("python scripts/run_experiments.py --out results", "code"),
          P("python scripts/build_reports.py", "code"),
          P("Appendix B. Key configuration values", "h1"),
          table([["Setting", "Value", "Setting", "Value"],
                 ["Control rate", "30 Hz", "Wave amplitude / period", "0.3 m / 4 s"],
                 ["Neighbour spacing", "0.6 m", "Wave delay", "T / N"],
                 ["Max speed / accel (plan)", "1.0 m/s / 2.0 m/s²", "Max tilt", "12°"],
                 ["Camera noise (est.)", "1.2 cm", "Altitude noise (est.)", "3 cm"],
                 ["HOLD: stale data", "0.25 s", "LAND: data lost", "1.5 s"],
                 ["HOLD: separation", "0.30 m", "LAND: HOLD longer than", "8 s"]], [4.4, 4.0, 4.4, 3.8]),
          PageBreak(),
          P("References", "h1"),
          ] + B(["Drona Aviation / Inter IIT Tech Meet 15.0, problem statement “Drona_Aviation.pdf”.",
                 "plutocontrol 2.0.0, Python package for Pluto drones (PyPI); source read for protocol details.",
                 "R. E. Kalman, “A new approach to linear filtering and prediction problems”, J. Basic Eng. 82(1), 1960.",
                 "K. J. Åström and R. M. Murray, <i>Feedback Systems</i>, Princeton University Press, 2008.",
                 "S. Garrido-Jurado et al., “Automatic generation and detection of highly reliable fiducial markers under occlusion”, Pattern Recognition 47(6), 2014.",
                 "Z. Zhang, “A flexible new technique for camera calibration”, IEEE TPAMI 22(11), 2000.",
                 "R. Hartley and A. Zisserman, <i>Multiple View Geometry in Computer Vision</i>, 2nd ed., Cambridge University Press, 2004."])
    build_pdf(os.path.join(out, "technical_report.pdf"), s, "Technical Report", "Pluto swarm · technical report (simulation results only)")


# ------------------------------------------------------------------------------------------- performance
def performance(res, m, out, hw):
    t1, t2 = m["task1_line"], m["task2_circle"]
    r1, r2 = m["repeatability_task1"], m["repeatability_task2"]
    d = m["drift_correction"]
    f = m["fault_scenarios"]
    s = cover("Performance and Testing Report", "Simulation results (Part A) and hardware results (Part B) are reported separately", STATUS)

    def trow(name, t):
        w = t["wave_tracking"]
        return [name, cm_(w["rms_3d_m"]), cm_(w["rms_xy_m"]), cm_(w["rms_z_m"]), cm_(w["p95_3d_m"]), cm_(w["max_3d_m"])]

    s += [P("Part A. Simulation results", "h1"),
          notice("<b>Everything in Part A comes from the simulator</b> (ground-truth positions are known there). Seeds and commands are in the technical report, Appendix A."),
          P("1. Tracking accuracy during the wave", "h2"),
          table([["Task", "RMS 3D (cm)", "RMS xy (cm)", "RMS z (cm)", "95th pct (cm)", "Max (cm)"],
                 trow("1 · line, seed 1", t1), trow("2 · circle, seed 1", t2)], [4.2, 2.4, 2.4, 2.4, 2.8, 2.4]), Spacer(1, 3),
          P("The two tasks give identical tracking numbers. That is expected here and not a copy-paste error: the wave is purely vertical, each drone holds its own horizontal slot, "
            "and the controller and noise are identical, so only the slot positions differ and the loop treats each slot the same way. It would not hold for a lateral wave."),
          figure(os.path.join(res, "fig_task1_line_wave.png"), 14.5, "Figure 1. Task 1: commanded versus achieved altitude for the four drones during the wave (simulation)."),
          figure(os.path.join(res, "fig_task2_circle_planview.png"), 12.5, "Figure 2. Task 2: plan view of the circle (simulation)."),
          P("2. Drift correction", "h2"),
          P(f"With the loop closed, wave RMS error is <b>{cm_(d['closed_loop_wave_rms_3d_m'])} cm</b>. With the loop opened (same plan and disturbances; each drone gets only feed-forward commands from the plan, "
            f"no position feedback) it is <b>{d['open_loop_wave_rms_3d_m']:.2f} m</b>, and the largest final error is {d['open_loop_final_max_error_m']:.1f} m. "
            "The open-loop run is deliberately extreme: the simulated drones carry constant pushes and gusts, which is what drift looks like without feedback."),
          figure(os.path.join(res, "fig_drift_correction.png"), 14.5, "Figure 3. Closed-loop versus open-loop tracking (simulation)."),
          P("3. Formation shape and synchronisation", "h2"),
          table([["Measure", "Task 1 (line)", "Task 2 (circle)"],
                 ["Shape error", f"line straightness {cm_(t1['shape']['line_straightness_rms_m'])} cm RMS", f"radius deviation {cm_(t2['shape']['circle_radius_dev_rms_m'])} cm RMS"],
                 ["Neighbour spacing error (RMS)", f"{cm_(t1['shape']['neighbour_spacing_err_rms_m'])} cm", f"{cm_(t2['shape']['neighbour_spacing_err_rms_m'])} cm"],
                 ["Mean wave lag behind plan", f"{t1['sync']['lag_mean_ms']:.0f} ms", f"{t2['sync']['lag_mean_ms']:.0f} ms"],
                 ["Neighbour delay error, RMS / max (planned delay 1.0 s)",
                  f"{t1['sync']['neighbour_delay_error_rms_ms']:.0f} / {t1['sync']['neighbour_delay_error_max_ms']:.0f} ms",
                  f"{t2['sync']['neighbour_delay_error_rms_ms']:.0f} / {t2['sync']['neighbour_delay_error_max_ms']:.0f} ms"],
                 ["Minimum separation", f"{t1['separation']['min_separation_m']:.2f} m", f"{t2['separation']['min_separation_m']:.2f} m"]], [6.6, 5.0, 5.0]), Spacer(1, 3),
          P("Lag is measured by cross-correlating each drone's achieved altitude with its planned altitude: positive means late. All drones share one plan clock, so the "
            "neighbour-to-neighbour delay error (about 13 ms RMS) is much smaller than each drone's own lag (about 53 ms mean), which is why the wave keeps its shape."),
          figure(os.path.join(res, "fig_separation.png"), 13.0, "Figure 4. Minimum pairwise separation over time (simulation)."),
          P("4. Localisation", "h2"),
          P(f"Estimate versus simulated truth: {cm_(t1['localisation']['est_rms_xy_m'])} cm RMS in x/y and {cm_(t1['localisation']['est_rms_z_m'])} cm in z "
            f"(95th percentile in x/y {cm_(t1['localisation']['est_p95_xy_m'])} cm). Of {t1['localisation']['meas_total']} measurements, "
            f"{t1['localisation']['meas_rejected_outlier']} were rejected as outliers. This is limited by the noise we assumed for the simulated camera, "
            "not by a measured camera."),
          figure(os.path.join(res, "fig_localisation.png"), 14.0, "Figure 5. Estimation error (simulation)."),
          P("5. Repeatability (20 random seeds)", "h2"),
          table([["", "Task 1", "Task 2"],
                 ["Completed flights", f"{int(r1['success_rate'] * r1['seeds'])} / {r1['seeds']}", f"{int(r2['success_rate'] * r2['seeds'])} / {r2['seeds']}"],
                 ["Wave RMS 3D, mean ± std", f"{r1['wave_rms_3d_cm_mean']:.2f} ± {r1['wave_rms_3d_cm_std']:.2f} cm", f"{r2['wave_rms_3d_cm_mean']:.2f} ± {r2['wave_rms_3d_cm_std']:.2f} cm"],
                 ["Worst seed: RMS / max", f"{r1['wave_rms_3d_cm_worst']:.1f} / {r1['wave_max_3d_cm_worst']:.1f} cm", f"{r2['wave_rms_3d_cm_worst']:.1f} / {r2['wave_max_3d_cm_worst']:.1f} cm"],
                 ["Worst minimum separation", f"{r1['min_separation_m_worst']:.2f} m", f"{r2['min_separation_m_worst']:.2f} m"]], [6.6, 5.0, 5.0]),
          figure(os.path.join(res, "fig_repeatability.png"), 8.5, "Figure 6. Spread of wave RMS error across seeds (simulation)."),
          P("6. Fault scenarios (circle formation)", "h2"),
          ]
    rows = [["Scenario", "Modes visited", "Wave RMS 3D", "Max excursion from slot", "Outcome"]]
    outcome = {
        "A": "Brief hold, flight completed normally.",
        "B": "Hold, then controlled landing of the whole swarm once data was lost for more than 1.5 s.",
        "C": "<b>Weak case.</b> The drone with no link keeps its last stick command and breached the geofence (about 2 m from its slot) while the others landed.",
        "D": "Disturbance rejected; flight completed.",
        "E": "Motors cut at the stop time. The log ends at the cut, so the 1.38 m shown in the raw data is the height at cut-off, not a landing.",
    }
    for k, v in f.items():
        rows.append([k, ", ".join(v["modes_visited"]), f"{v['wave_rms_3d_m'] * 100:.1f} cm", f"{v['max_horizontal_excursion_from_slot_m']:.2f} m", outcome[k[0]]])
    s += [table(rows, [4.0, 2.4, 1.9, 2.4, 5.9]), Spacer(1, 3),
          P("Scenario C matters. If the real firmware does not stop or land a drone that loses Wi-Fi, a link loss is dangerous and cannot be fixed by the other drones. "
            "Ask Drona what the firmware does."),
          figure(os.path.join(res, "fig_fault_scenarios.png"), 9.5, "Figure 7. Fault scenarios: altitude and mode over time (simulation)."),
          PageBreak(),
          P("Part B. Hardware results", "h1")]
    if not hw:
        s += [notice("<b>PENDING. No hardware flights have been performed.</b> No hardware number appears anywhere in this report. This part is a template and a protocol "
                     "so the results can be added consistently once Airlink access (from 16 November) or real drones are available."),
              P("Protocol", "h2")] + B([
                  "Run the bench check (<font name='DVM'>scripts/hardware_check.py</font>, never arms), then the dry run, then low short hops, then the full flight.",
                  "For each task: at least 5 flights. Record completion, safety events and the flight log CSV.",
                  "Compute metrics with <font name='DVM'>scripts/analyse_log.py</font>. Hardware accuracy is measured against the <b>camera estimate</b> (no independent ground truth), "
                  "so it includes localisation error; state this beside every number.",
                  "Where possible, add an independent measurement (second camera or ruler marks on the floor) and report the difference.",
                  "Report hardware and simulation side by side but never merged; explain every large difference."]) + [
              P("Results template (to be filled)", "h2"),
              table([["Metric", "Task 1 hardware", "Task 2 hardware", "Simulation (Part A)"],
                     ["Flights completed", "PENDING", "PENDING", "20 / 20"],
                     ["Wave RMS 3D (cm)", "PENDING", "PENDING", f"{cm_(t1['wave_tracking']['rms_3d_m'])} / {cm_(t2['wave_tracking']['rms_3d_m'])}"],
                     ["Mean wave lag (ms)", "PENDING", "PENDING", f"{t1['sync']['lag_mean_ms']:.0f}"],
                     ["Minimum separation (m)", "PENDING", "PENDING", f"{t1['separation']['min_separation_m']:.2f} / {t2['separation']['min_separation_m']:.2f}"],
                     ["HOLD / LAND events", "PENDING", "PENDING", "0 / 0"]], [4.6, 4.0, 4.0, 4.0])]
    else:
        s += [notice("Hardware numbers below are from the camera/sensor estimate; there is no independent ground truth unless stated.")]
        rows = [["Run", "Completed", "Wave RMS 3D (cm)", "Mean lag (ms)", "Min separation (m)", "Time in HOLD / LAND (s)"]]
        for name, h in hw.items():
            w = h.get("wave_tracking", {})
            sy = h.get("sync", {})
            md = h.get("modes", {})
            rows.append([name, str(h.get("completed")), cm_(w["rms_3d_m"]) if "rms_3d_m" in w else "n/a",
                         f"{sy['lag_mean_ms']:.0f}" if "lag_mean_ms" in sy else "n/a",
                         f"{h['separation']['min_separation_m']:.2f}", f"{md.get('time_in_HOLD_s', 0):.1f} / {md.get('time_in_LAND_s', 0):.1f}"])
        s += [table(rows, [3.8, 2.0, 3.0, 2.4, 2.8, 2.6])]
    s += [P("Part C. Test summary", "h1"),
          P(f"{sum(x[1] for x in TESTS)} automated tests (pytest); all passed at the last full run. See the technical report, Section 11, for coverage and for what the tests cannot show. "
            "Notably, a deliberately flipped controller sign did not make any simulation test fail, so stick directions must be verified on a real drone."),
          P("Part D. Known limits of these results", "h1")] + B([
              "A single simulator model; real Pluto dynamics, latencies and noise are unknown.",
              "Seeds vary noise and disturbances but not the model structure, so the spread in Part A understates real-world variation.",
              "Wave type, arena size and scoring rules are assumptions (technical report, Section 2)."])
    build_pdf(os.path.join(out, "performance_report.pdf"), s, "Performance and Testing Report", "Pluto swarm · performance and testing report (Part A simulation; Part B hardware pending)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = json.load(open(os.path.join(a.results, "metrics.json")))
    imgs = {"arch": os.path.join(a.out, "architecture.png"), "safety": os.path.join(a.out, "safety.png")}
    architecture_diagram(imgs["arch"])
    safety_diagram(imgs["safety"])
    technical(a.results, m, a.out, imgs)
    performance(a.results, m, a.out, load_hw(a.results))
    print("wrote", os.path.join(a.out, "technical_report.pdf"), "and", os.path.join(a.out, "performance_report.pdf"))


if __name__ == "__main__":
    main()
