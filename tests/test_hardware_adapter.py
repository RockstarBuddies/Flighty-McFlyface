import struct
import time

import numpy as np
import pytest

from swarm.config import load_config
from swarm.hardware import MspFrameParser, PlutoAltitudeSource, PlutoDrone, parse_altitude
from swarm.runner import SwarmController
from swarm.sim import SimPositionSource, SimWorld
from swarm.trajectory import SwarmPlan
from tests.fake_pluto import FakePluto, msp_response


# ------------------------------------------------------------------ MSP parser
def test_parser_reads_altitude_frame():
    p = MspFrameParser()
    frames = p.feed(msp_response(109, struct.pack("<ih", 123, -4)))
    assert frames == [(109, struct.pack("<ih", 123, -4))]
    assert parse_altitude(frames[0][1]) == (1.23, -0.04)


def test_parser_handles_split_merged_and_garbage():
    f1 = msp_response(108, b"\x01\x02\x03\x04\x05\x06")
    f2 = msp_response(109, struct.pack("<ih", 250, 0))
    stream = b"junk$" + f1 + b"\x00\x00" + f2
    p = MspFrameParser()
    got = []
    for i in range(0, len(stream), 3):  # arrives in tiny chunks
        got += p.feed(stream[i : i + 3])
    assert [c for c, _ in got] == [108, 109]
    assert parse_altitude(got[1][1])[0] == 2.5


def test_parser_rejects_bad_checksum_and_resyncs():
    bad = bytearray(msp_response(109, struct.pack("<ih", 100, 0)))
    bad[-1] ^= 0xFF
    good = msp_response(109, struct.pack("<ih", 200, 0))
    p = MspFrameParser()
    got = p.feed(bytes(bad) + good)
    assert len(got) == 1 and parse_altitude(got[0][1])[0] == 2.0
    assert p.frames_bad >= 1


def test_parser_negative_height_and_short_payloads():
    assert parse_altitude(struct.pack("<ih", -30, 0))[0] == -0.3
    assert parse_altitude(struct.pack("<h", 150)) == (1.5, None)
    assert parse_altitude(b"\x01") is None


# --------------------------------------------------------------- adapter unit
def make_drone(**kw):
    fake = FakePluto()
    d = PlutoDrone(0, "192.168.1.101", pluto_factory=lambda ip, port: fake, **kw)
    return d, fake


def test_connect_failure_raises():
    fake = FakePluto()
    fake.refuse = True
    d = PlutoDrone(0, "1.2.3.4", pluto_factory=lambda ip, port: fake)
    with pytest.raises(ConnectionError):
        d.connect()


def test_send_rc_sets_fields_and_clips():
    d, fake = make_drone()
    d.connect()
    d.send_rc(1234, 1700, 1500, 1500)
    assert (fake.rcRoll, fake.rcPitch, fake.rcYaw, fake.rcThrottle) == (1234, 1700, 1500, 1500)
    d.send_rc(0, 5000, 1500, 99999)
    assert (fake.rcRoll, fake.rcPitch, fake.rcThrottle) == (1000, 2000, 2000)
    d.disconnect()


def test_arm_takeoff_land_disarm_use_library_calls():
    d, fake = make_drone()
    d.connect()
    d.arm()
    d.takeoff()
    d.send_rc(1500, 1500, 1500, 1500)
    d.land()
    d.disarm()
    # (the library's take_off() itself calls disarm() then re-arms, so only check the adapter-level order)
    assert [c for c in fake.calls if c in ("arm", "take_off", "land")] == ["arm", "take_off", "land"]
    assert fake.calls[-1] == "disarm"
    assert fake.rcThrottle == 1300 and fake.rcAUX4 == 1200  # disarmed
    d.disconnect()


def test_land_sends_neutral_sticks_first():
    d, fake = make_drone()
    d.connect()
    d.send_rc(1900, 1900, 1500, 1900)
    d.land()
    assert (fake.rcRoll, fake.rcPitch, fake.rcThrottle) == (1500, 1500, 1500)
    assert fake.command_type == 2


def test_dead_writer_thread_is_reported_as_lost_link():
    d, fake = make_drone()
    d.connect()
    assert d.link_alive()
    fake.writer_dies = True  # the library's thread dies silently...
    time.sleep(0.1)
    assert fake.connected is True  # ...while the library still claims to be connected
    assert not d.link_alive()
    with pytest.raises(ConnectionError):
        d.send_rc(1500, 1500, 1500, 1500)
    d.disconnect()


def test_emergency_stop_never_raises_and_blocks_further_commands():
    d, fake = make_drone()
    d.connect()
    fake.writer_dies = True
    time.sleep(0.1)
    d.emergency_stop()  # must not raise even with a dead link
    assert fake.rcAUX4 == 1200
    d.send_rc(1800, 1800, 1500, 1800)  # ignored after e-stop
    assert fake.rcRoll != 1800


def test_altitude_reader_delivers_measurements():
    d, fake = make_drone(altitude_latency=0.05)
    d.connect()
    from tests.fake_pluto import SimDrone  # noqa: F401  (import check only)

    fake._rx += msp_response(109, struct.pack("<ih", 87, 0))
    t0 = time.monotonic()
    m = None
    while time.monotonic() - t0 < 1.0 and m is None:
        m = d.pop_altitude()
        time.sleep(0.01)
    assert m is not None and m.kind == "baro" and m.z == pytest.approx(0.87)
    assert m.stamp < time.monotonic()  # latency already subtracted
    assert d.pop_altitude() is None  # no repeat
    d.disconnect()


# --------------------------------------------- full controller through the adapter
def run_through_adapter(takeoff_mode="stick", faults=None, seed=3):
    cfg = load_config(overrides={"formation": {"type": "circle"}, "timing": {"takeoff_mode": takeoff_mode}})
    plan = SwarmPlan(cfg)
    world = SimWorld(cfg, plan.xy, seed)
    fakes, links = {}, {}
    for spec in cfg.drones:
        fp = FakePluto(sim_drone=world.drones[spec.id], world=world)
        fakes[spec.id] = fp
        links[spec.id] = PlutoDrone(spec.id, spec.ip, pluto_factory=lambda ip, port, fp=fp: fp, altitude_latency=0.0)
        links[spec.id].connect()
    # camera x,y from the simulator; altitude through the adapter's MSP parsing
    from swarm.vision import CompositeSource

    cam = SimPositionSource(world)

    class CamXYOnly:
        def poll(self, t):
            return [m for m in cam.poll(t) if m.kind == "camera"]

    # the adapter's reader threads stamp with wall-clock; here we drive simulated time, so use sim time
    sim_clock = lambda: world.t
    for l in links.values():
        l.clock = sim_clock
    alt = PlutoAltitudeSource(links)
    ctl = SwarmController(cfg, plan, links, CompositeSource(CamXYOnly(), alt), truth_fn=world.truth)
    ctl.preflight()
    dt = cfg.dt
    t = 0.0

    def step(t_new):
        # advance physics in small steps, pumping the fake libraries like the 45 Hz writer thread
        while world.t < t_new - 1e-9:
            for fp in fakes.values():
                fp.pump()
            world.advance_to(min(world.t + 1 / 45, t_new))
        time.sleep(0.002)  # let the reader threads run

    while not ctl.localisation_ready(t):
        t += dt
        step(t)
        ctl.prepare(t)
        assert t < 5
    ctl.check_drone_identity()
    ctl.start(t)
    t_start = t
    done = False
    while not done and t - t_start < plan.duration + 30:
        t += dt
        step(t)
        done = ctl.tick(t)
    for l in links.values():
        l.disconnect()
    return ctl, world, plan, t - t_start, fakes


@pytest.mark.parametrize("mode", ["stick", "firmware"])
def test_whole_flight_through_pluto_adapter(mode):
    ctl, world, plan, dur, fakes = run_through_adapter(mode)
    a = ctl.log.finalize()
    err = np.linalg.norm(a["truth"] - a["ref"], axis=2)
    m = a["phase"] == "wave"
    assert ctl.finished and ctl.events.count("ERROR") == 0
    assert np.sqrt((err[m] ** 2).mean()) < 0.12
    assert np.all(world.truth()[:, 2] < 0.05)
    # every drone was told to arm, and landed + disarmed at the end
    for fp in fakes.values():
        assert "arm" in fp.calls and fp.calls[-1] == "disarm" and "land" in fp.calls
        if mode == "firmware":
            assert "take_off" in fp.calls


def test_link_death_mid_flight_triggers_safety_landing():
    """The library's writer thread dies for one drone during the wave."""
    cfg = load_config(overrides={"formation": {"type": "circle"}})
    plan = SwarmPlan(cfg)
    world = SimWorld(cfg, plan.xy, 3)
    fakes, links = {}, {}
    for spec in cfg.drones:
        fp = FakePluto(sim_drone=world.drones[spec.id], world=world)
        fakes[spec.id] = fp
        links[spec.id] = PlutoDrone(spec.id, spec.ip, pluto_factory=lambda ip, port, fp=fp: fp, altitude_latency=0.0)
        links[spec.id].connect()
        links[spec.id].clock = lambda: world.t
    from swarm.vision import CompositeSource

    cam = SimPositionSource(world)

    class CamOnly:
        def poll(self, t):
            return [m for m in cam.poll(t) if m.kind == "camera"]

    ctl = SwarmController(cfg, plan, links, CompositeSource(CamOnly(), PlutoAltitudeSource(links)), truth_fn=world.truth)
    dt, t = cfg.dt, 0.0

    def step(t_new):
        while world.t < t_new - 1e-9:
            for k, fp in fakes.items():
                if fp.connected and not fp.writer_dies:
                    fp.pump()
            world.advance_to(min(world.t + 1 / 45, t_new))
        time.sleep(0.002)

    while not ctl.localisation_ready(t):
        t += dt
        step(t)
        ctl.prepare(t)
    ctl.start(t)
    t0, killed, done = t, False, False
    while not done and t - t0 < 60:
        t += dt
        step(t)
        if not killed and t - t0 > 12:
            fakes[2].writer_dies = True
            killed = True
        done = ctl.tick(t)
    for l in links.values():
        l.disconnect()
    a = ctl.log.finalize()
    assert "LAND" in set(a["mode"])
    assert any("lost" in e["msg"] for e in ctl.events.events)
    assert "send failed" in " ".join(e["msg"] for e in ctl.events.events)
