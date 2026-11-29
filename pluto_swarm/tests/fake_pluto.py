"""A stand-in for `plutocontrol.Pluto` that mimics the parts of the real library we depend on
(attribute names, locking, writer thread semantics, MSP framing). It can be wired to the
simulated physics so the whole controller can run through swarm.hardware.PlutoDrone.

It is only as good as my reading of the library source; it is NOT the real drone."""
import struct
import threading
import time

from swarm.sim import SimDrone


def msp_response(cmd: int, payload: bytes) -> bytes:
    size = len(payload)
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    return b"$M>" + bytes([size, cmd]) + payload + bytes([chk])


class FakePluto:
    def __init__(self, ip="192.168.4.1", port=23, sim_drone: SimDrone = None, world=None):
        self.TCP_IP, self.TCP_PORT = ip, port
        self.rcRoll = self.rcPitch = self.rcYaw = 1500
        self.rcThrottle = 1500
        self.rcAUX1, self.rcAUX2, self.rcAUX3, self.rcAUX4 = 1500, 1000, 1500, 1000
        self.command_type = 0
        self.connected = False
        self.thread = None
        self._lock = threading.Lock()
        self._rx = bytearray()
        self.sim_drone = sim_drone
        self.world = world
        self.calls = []
        self.refuse = False  # simulate a failed connect
        self.writer_dies = False

    # ---- library API ----
    def connect(self):
        if self.refuse:
            return
        self.connected = True
        self.thread = threading.Thread(target=lambda: self._idle(), daemon=True)
        self.thread.start()

    def _idle(self):
        while self.connected and not self.writer_dies:
            time.sleep(0.01)

    def disconnect(self):
        self.connected = False

    def arm(self):
        self.calls.append("arm")
        with self._lock:
            self.rcRoll = self.rcYaw = self.rcPitch = 1500
            self.rcThrottle = 1000
            self.rcAUX4 = 1500

    def disarm(self):
        self.calls.append("disarm")
        with self._lock:
            self.rcThrottle = 1300
            self.rcAUX4 = 1200

    def take_off(self):
        self.calls.append("take_off")
        self.disarm()
        with self._lock:
            self.rcRoll = self.rcYaw = self.rcPitch = 1500
            self.rcThrottle = 1800
            self.rcAUX4 = 1500
            self.command_type = 1

    def land(self):
        self.calls.append("land")
        with self._lock:
            self.command_type = 2

    def receive_packet(self):
        if self._rx:
            d = bytes(self._rx)
            self._rx.clear()
            return d
        return b""

    # ---- bridge to the simulator (stands in for the writer thread + flight controller) ----
    def pump(self):
        """Call once per physics/control step: forward RC fields to the simulated drone and queue
        telemetry frames the way the real writer thread's requests would produce them."""
        d, w = self.sim_drone, self.world
        with self._lock:
            roll, pitch, yaw, thr = self.rcRoll, self.rcPitch, self.rcYaw, self.rcThrottle
            aux4, cmd = self.rcAUX4, self.command_type
            self.command_type = 0
        if aux4 == 1200:
            d.armed = False
        elif aux4 == 1500 and not d.armed and not d.killed:
            d.armed = True
        if cmd == 1:
            d.armed, d.auto_takeoff = True, True
        elif cmd == 2:
            d.landing = True
        d.queue.append((w.t, (roll, pitch, yaw, thr)))
        h_cm = int(round(max(0.0, d.pos[2]) * 100))
        noise = b"\x01\x02$\x6d"  # stray bytes that look a bit like a header
        self._rx += noise + msp_response(108, struct.pack("<hhh", 12, -5, 90))
        self._rx += msp_response(109, struct.pack("<ih", h_cm, 0))
