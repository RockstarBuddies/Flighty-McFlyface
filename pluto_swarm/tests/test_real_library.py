"""Tests of swarm.hardware.PlutoDrone against the REAL `plutocontrol` library, talking over a real TCP
socket to a small local server that speaks the drone's MSP v1 protocol.

This checks the adapter <-> library contract (field names, channel order, arm/land behaviour,
telemetry parsing, link-death detection). It does NOT test the real drone's firmware behaviour.
Skipped automatically if plutocontrol is not installed."""
import socket
import struct
import threading
import time

import pytest

pytest.importorskip("plutocontrol")

from swarm.hardware import PlutoDrone  # noqa: E402


class FakeDroneServer:
    def __init__(self, height_cm=123):
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.height_cm = height_cm
        self.frames = []
        self.conn = None
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.conn, _ = self.srv.accept()
        self.conn.settimeout(0.2)
        buf = bytearray()
        while not self.stop:
            try:
                d = self.conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not d:
                break
            buf += d
            while True:
                i = buf.find(b"$M<")
                if i < 0 or len(buf) < i + 5:
                    break
                size, cmd = buf[i + 3], buf[i + 4]
                if len(buf) < i + 6 + size:
                    break
                payload = bytes(buf[i + 5 : i + 5 + size])
                del buf[: i + 6 + size]
                self.frames.append((cmd, payload))
                if cmd == 109:
                    pl = struct.pack("<ih", self.height_cm, 0)
                    chk = len(pl) ^ 109
                    for b in pl:
                        chk ^= b
                    try:
                        self.conn.sendall(b"$M>" + bytes([len(pl), 109]) + pl + bytes([chk]))
                    except OSError:
                        pass

    def last_rc(self):
        rc = [p for c, p in self.frames if c == 200]
        return struct.unpack("<8H", rc[-1]) if rc else None

    def close(self):
        self.stop = True
        try:
            self.conn.close()
        except Exception:
            pass


@pytest.fixture
def rig():
    srv = FakeDroneServer()
    d = PlutoDrone(0, "127.0.0.1", srv.port)
    d.connect()
    yield srv, d
    d.disconnect()
    srv.close()


def wait_for(cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_real_library_sends_sticks_in_expected_channel_order(rig):
    srv, d = rig
    assert d.link_alive()
    d.send_rc(1600, 1400, 1450, 1550)
    assert wait_for(lambda: srv.last_rc() and srv.last_rc()[0] == 1600)
    roll, pitch, throttle, yaw = srv.last_rc()[:4]  # the library's channel order
    assert (roll, pitch, throttle, yaw) == (1600, 1400, 1550, 1450)


def test_real_library_arm_and_land_behaviour(rig):
    srv, d = rig
    d.arm()
    assert wait_for(lambda: srv.last_rc() and srv.last_rc()[2] == 1000 and srv.last_rc()[7] == 1500)  # throttle low, AUX4 armed
    d.send_rc(1700, 1700, 1500, 1800)
    d.land()
    assert wait_for(lambda: srv.last_rc() and srv.last_rc()[:4] == (1500, 1500, 1500, 1500))  # neutral sticks
    assert wait_for(lambda: any(c == 217 for c, _ in srv.frames))  # the library's land command
    d.disarm()
    assert wait_for(lambda: srv.last_rc() and srv.last_rc()[7] == 1200)


def test_real_library_telemetry_gives_height_in_metres(rig):
    srv, d = rig
    assert wait_for(lambda: d.latest_height() is not None)
    assert d.latest_height() == pytest.approx(1.23)
    assert d.parser.frames_bad == 0
    m = None
    assert wait_for(lambda: (d.pop_altitude() is not None))


def test_real_library_dead_link_is_detected_quickly(rig):
    srv, d = rig
    assert d.link_alive()
    srv.close()
    assert wait_for(lambda: not d.link_alive(), timeout=5.0)
    with pytest.raises(ConnectionError):
        d.send_rc(1500, 1500, 1500, 1500)
    d.emergency_stop()  # must not raise on a dead link


def test_real_library_unreachable_drone_raises_cleanly():
    d = PlutoDrone(0, "127.0.0.1", 1)  # nothing listens on port 1
    with pytest.raises(ConnectionError):
        d.connect()
