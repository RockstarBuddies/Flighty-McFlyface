"""Configuration for the Pluto swarm platform.

Everything that may change between the simulator, the Airlink test rig and the
final demo (arena size, drone count, IPs, wave shape, safety limits, gains)
lives here so the algorithms never contain magic numbers.

NOTE: arena size, drone IPs, stick-to-tilt mapping and the wave definition are
ASSUMPTIONS until confirmed by Drona Aviation (see README, "Open questions").
"""
import dataclasses
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml


@dataclass
class DroneSpec:
    id: int
    ip: str
    marker_id: int


@dataclass
class ArenaConfig:
    x_min: float = 0.0
    x_max: float = 3.0
    y_min: float = 0.0
    y_max: float = 3.0
    z_max: float = 2.0
    planning_margin: float = 0.25  # planned paths must stay this far inside the walls


@dataclass
class FormationConfig:
    type: str = "line"  # "line" | "circle"
    center: Tuple[float, float] = (1.5, 1.5)
    line_spacing: float = 0.6  # metres between neighbours (line)
    line_axis: str = "y"  # axis the line runs along: "x" or "y"
    circle_radius: float = 0.6  # metres; auto-increased for large N (see formations.py)
    min_chord: float = 0.6  # circle radius is grown so neighbours are >= this far apart
    hover_altitude: float = 1.0


@dataclass
class WaveConfig:
    kind: str = "altitude"  # "altitude" | "lateral" (line: sideways, circle: radial)
    amplitude: float = 0.3  # metres
    period: float = 4.0  # seconds per oscillation
    delay: Optional[float] = None  # seconds between neighbours; None -> period / N
    cycles: int = 3
    ramp: float = 2.0  # seconds to fade amplitude in/out


@dataclass
class TimingConfig:
    takeoff_time: float = 5.0
    pre_hold: float = 2.0
    post_hold: float = 2.0
    landing_time: float = 5.0
    land_floor: float = 0.10  # plan descends to this height, then firmware land()
    # "stick": the plan's own takeoff phase climbs with the throttle stick (what the simulator
    # does). "firmware": use the drone's built-in auto-takeoff command, wait until every drone is
    # airborne and steady, then start the plan at its hover phase. Which one works on a real Pluto
    # must be confirmed on the bench (README "First hardware session").
    takeoff_mode: str = "stick"
    takeoff_ready_z: float = 0.5  # firmware mode: every drone must be above this height...
    takeoff_ready_hold: float = 0.5  # ...and steady for this long before the plan starts
    takeoff_wait_max: float = 10.0  # firmware mode: give up and land after this long


@dataclass
class LimitsConfig:
    min_separation: float = 0.35  # planned 3D distance between any two drones (m)
    max_speed: float = 1.0  # m/s
    max_accel: float = 2.0  # m/s^2


@dataclass
class ControlConfig:
    rate_hz: float = 30.0
    kp_xy: float = 1.2  # position error -> velocity
    kv_xy: float = 1.8  # velocity error -> acceleration
    ki_xy: float = 0.9
    kp_z: float = 3.0
    ki_z: float = 0.25
    v_max_xy: float = 0.8
    v_max_z: float = 0.8
    int_limit_xy: float = 1.2  # m/s^2 of integral action
    int_limit_z: float = 0.4  # m/s of integral action
    # Stick <-> physical mapping (ASSUMED; must be identified on the real drone)
    max_tilt_deg: float = 12.0
    max_climb: float = 1.0  # m/s at full throttle stick deflection
    nominal_drag: float = 0.5  # controller's own model of the drone (sim truth differs)
    pitch_sign: int = 1  # +x is "forward"
    roll_sign: int = 1  # +y is "right"
    rc_min: int = 1000
    rc_max: int = 2000


@dataclass
class EstimatorConfig:
    q_acc_xy: float = 1.0
    q_acc_z: float = 6.0
    r_cam: float = 0.012  # camera x/y std (m)
    r_baro: float = 0.03  # altitude std (m)
    gate_sigma: float = 4.0
    gate_min: float = 0.10  # never gate tighter than this (m)
    reinit_after_rejects: int = 6
    arena_margin: float = 0.5  # measurement outside arena by more than this -> invalid


@dataclass
class SafetyConfig:
    stale_hold: float = 0.25  # no camera for this long -> HOLD (pause the timeline)
    loss_timeout: float = 1.5  # no camera for this long -> LAND
    comm_fail_limit: int = 10  # consecutive failed sends -> drone considered lost
    sep_warn: float = 0.45
    sep_crit: float = 0.30
    sep_land_after: float = 3.0
    dev_warn: float = 0.25
    dev_hold: float = 0.50
    dev_land: float = 0.80
    dev_land_after: float = 2.5
    resume_delay: float = 0.5  # conditions must be clear this long before resuming
    land_rate: float = 0.30  # m/s controlled descent
    hold_land_after: float = 8.0  # stuck in HOLD this long -> LAND


@dataclass
class VisionConfig:
    """Overhead-camera localisation (see swarm/vision.py). All values are ASSUMPTIONS to be
    replaced by what Drona Aviation's setup actually provides."""

    source: str = "0"  # cv2.VideoCapture device index ("0") or stream URL / video file
    calibration_file: str = "configs/camera.json"  # written by scripts/calibrate_camera.py
    dictionary: str = "DICT_4X4_50"
    marker_height: float = 0.03  # marker centre above the drone's altitude reading (m)
    min_marker_px: float = 14.0  # smaller detections are rejected as unreliable
    camera_latency: float = 0.08  # capture-to-processing delay to subtract from frame stamps (s)
    frame_width: int = 1280
    frame_height: int = 720
    # floor reference markers used by scripts/calibrate_camera.py: id -> [x, y, z] in arena metres
    floor_markers: dict = field(default_factory=dict)


@dataclass
class HardwareConfig:
    port: int = 23  # plutocontrol default
    altitude_latency: float = 0.05  # age of the altitude telemetry when it arrives (s); measure it
    connect_timeout: float = 8.0


@dataclass
class SimConfig:
    seed: int = 1
    physics_hz: float = 120.0
    gravity: float = 9.81
    drag: float = 0.60  # 1/s (true value; controller assumes nominal_drag)
    tilt_tau: float = 0.12  # attitude response time constant (s)
    climb_tau: float = 0.25
    cmd_latency: float = 0.04  # radio/Wi-Fi command delay (s)
    wind_bias_sigma: float = 0.12  # m/s^2 constant per-drone bias (motor mismatch / trim)
    gust_sigma: float = 0.08  # m/s^2 OU gust
    gust_tau: float = 2.0
    climb_bias_sigma: float = 0.04  # m/s constant altitude-hold bias
    land_rate: float = 0.30
    auto_takeoff_height: float = 0.8  # where the simulated firmware auto-takeoff stops
    camera_hz: float = 30.0
    cam_sigma: float = 0.012
    cam_dropout: float = 0.03
    cam_outlier_prob: float = 0.005
    cam_latency: float = 0.06
    cam_jitter: float = 0.015
    baro_hz: float = 20.0
    baro_sigma: float = 0.03
    baro_bias_sigma: float = 0.02
    baro_latency: float = 0.03
    init_pos_sigma: float = 0.03  # operator placement error on the ground (m)
    send_loss_prob: float = 0.0


@dataclass
class SwarmConfig:
    n_drones: int = 4
    drones: List[DroneSpec] = field(default_factory=list)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    formation: FormationConfig = field(default_factory=FormationConfig)
    wave: WaveConfig = field(default_factory=WaveConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    sim: SimConfig = field(default_factory=SimConfig)

    def __post_init__(self):
        specs = []
        for i in range(self.n_drones):
            if i < len(self.drones):
                d = self.drones[i]
                specs.append(DroneSpec(**d) if isinstance(d, dict) else d)
            else:
                # PLACEHOLDER addresses: replace with the IPs supplied by Drona Aviation.
                specs.append(DroneSpec(id=i, ip=f"192.168.1.{101 + i}", marker_id=i))
        self.drones = specs

    @property
    def wave_delay(self) -> float:
        w = self.wave
        return w.delay if w.delay is not None else w.period / self.n_drones

    @property
    def dt(self) -> float:
        return 1.0 / self.control.rate_hz


def _build(cls, data: dict):
    kwargs = {}
    names = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        ftype = names[key].type
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            value = _build(ftype, value)
        if key in ("center",) and isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: dict) -> SwarmConfig:
    return _build(SwarmConfig, data or {})


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> SwarmConfig:
    """Load a YAML config (or defaults) and apply a nested dict of overrides."""
    data: dict = {}
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    if overrides:
        data = _deep_merge(data, overrides)
    return config_from_dict(data)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
