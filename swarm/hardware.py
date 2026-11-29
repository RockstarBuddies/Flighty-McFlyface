"""Real-drone adapters for the Pluto, built on the `plutocontrol` library (v2.0.0 source was read
to write this; behaviour below follows that source).

NOT YET RUN ON A REAL DRONE. Everything here is tested only against a fake that mimics the
library (tests/fake_pluto.py). Use scripts/hardware_check.py first (no arming), and follow the
"First hardware session" checklist in the README before any flight.

What plutocontrol does (from its source):
  * Pluto(ip, port=23).connect() opens a TCP socket and starts a background thread that resends
    the RC channel fields (rcRoll, rcPitch, rcThrottle, rcYaw, rcAUX1..4) at ~45 Hz and requests
    telemetry from the flight controller (MSP v1). The thread has no error handling, so if the
    Wi-Fi drops it can die silently while `connected` stays True -> we check `thread.is_alive()`.
  * arm(): throttle 1000, AUX4 1500.   disarm(): AUX4 1200 (motors stop).
  * take_off() / land(): firmware auto-takeoff / auto-land commands.
  * Throttle 1500 is "hold height"; 1800 climbs, 1300 descends (increase_height/decrease_height).
  * The library's get_*() calls print and block, so we do NOT use them in the control loop.
    Instead one reader thread per drone parses the telemetry frames the writer thread already
    requests (MSP_ALTITUDE = 109: int32 height in cm, int16 vario).
"""
import struct
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from .interfaces import DroneInterface, Measurement, PositionSource

MSP_ALTITUDE = 109


class MspFrameParser:
    """Incremental MSP v1 response parser: '$' 'M' '>' size cmd payload checksum.
    Tolerates split/merged chunks, garbage bytes and bad checksums (it resynchronises)."""

    MAX_BUF = 8192

    def __init__(self):
        self.buf = bytearray()
        self.frames_ok = 0
        self.frames_bad = 0

    def feed(self, data: bytes) -> List[Tuple[int, bytes]]:
        self.buf += data
        if len(self.buf) > self.MAX_BUF:
            del self.buf[: len(self.buf) - self.MAX_BUF]
        out: List[Tuple[int, bytes]] = []
        while True:
            i = self.buf.find(b"$M")
            if i < 0:
                if len(self.buf) > 1:
                    del self.buf[:-1]  # keep a possible trailing '$'
                break
            if i > 0:
                del self.buf[:i]
            if len(self.buf) < 5:
                break
            direction, size, cmd = self.buf[2], self.buf[3], self.buf[4]
            if len(self.buf) < 6 + size:
                break
            payload = bytes(self.buf[5 : 5 + size])
            chk = self.buf[5 + size]
            calc = size ^ cmd
            for b in payload:
                calc ^= b
            if direction == 0x3E and chk == calc:  # '>' = response from the drone
                out.append((cmd, payload))
                self.frames_ok += 1
                del self.buf[: 6 + size]
            else:
                self.frames_bad += 1
                del self.buf[:2]  # resync: skip this '$M' and look for the next one
        return out


def parse_altitude(payload: bytes) -> Optional[Tuple[float, Optional[float]]]:
    """MSP_ALTITUDE payload -> (height_m, vario_m_s or None)."""
    if len(payload) >= 6:
        h, v = struct.unpack("<ih", payload[:6])
        return h / 100.0, v / 100.0
    if len(payload) >= 4:
        return struct.unpack("<i", payload[:4])[0] / 100.0, None
    if len(payload) == 2:
        return struct.unpack("<h", payload)[0] / 100.0, None
    return None


class PlutoDrone(DroneInterface):
    def __init__(
        self,
        drone_id: int,
        ip: str,
        port: int = 23,
        pluto_factory: Optional[Callable[..., object]] = None,
        altitude_latency: float = 0.05,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.drone_id = drone_id
        self.ip, self.port = ip, port
        self._factory = pluto_factory
        self.altitude_latency = altitude_latency
        self.clock = clock
        self.p = None
        self.connected = False
        self._estopped = False
        self._reader: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.parser = MspFrameParser()
        self._lock = threading.Lock()
        self._alt: Optional[Tuple[float, float]] = None  # (height_m, stamp)
        self._alt_new = False
        self.alt_frames = 0

    # ------------------------------------------------------------ connection
    def connect(self) -> None:
        if self._factory is None:
            try:
                from plutocontrol import Pluto  # imported lazily: not needed for simulation
            except ImportError as e:
                raise ConnectionError("the 'plutocontrol' package is not installed (pip install plutocontrol)") from e
            self._factory = Pluto
        self.p = self._factory(ip=self.ip, port=self.port)
        self.p.connect()
        if not getattr(self.p, "connected", False):
            raise ConnectionError(f"drone {self.drone_id}: could not connect to {self.ip}:{self.port}")
        self.connected = True
        self._stop.clear()
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name=f"pluto-rx-{self.drone_id}")
        self._reader.start()

    def disconnect(self) -> None:
        self._stop.set()
        if self.p is not None:
            try:
                self.p.disconnect()
            except Exception:
                pass
        self.connected = False

    def link_alive(self) -> bool:
        """True while the library's writer thread is running (it dies silently on a dropped link)."""
        if not self.connected or self.p is None or not getattr(self.p, "connected", False):
            return False
        th = getattr(self.p, "thread", None)
        return th is not None and th.is_alive()

    def _check(self):
        if not self.link_alive():
            raise ConnectionError(f"drone {self.drone_id}: link to {self.ip} is down")

    # ------------------------------------------------------------- telemetry
    def _read_loop(self):
        while not self._stop.is_set():
            try:
                data = self.p.receive_packet()
            except Exception:
                data = b""
            if not data:
                time.sleep(0.005)
                continue
            now = self.clock()
            for cmd, payload in self.parser.feed(data):
                if cmd == MSP_ALTITUDE:
                    alt = parse_altitude(payload)
                    if alt is not None:
                        with self._lock:
                            self._alt = (alt[0], now - self.altitude_latency)
                            self._alt_new = True
                            self.alt_frames += 1

    def latest_height(self) -> Optional[float]:
        with self._lock:
            return self._alt[0] if self._alt else None

    def pop_altitude(self) -> Optional[Measurement]:
        """Newest altitude sample if one arrived since the last call."""
        with self._lock:
            if not self._alt_new or self._alt is None:
                return None
            self._alt_new = False
            h, stamp = self._alt
        return Measurement(self.drone_id, stamp, z=h, kind="baro")

    # --------------------------------------------------------------- control
    def arm(self) -> None:
        if self._estopped:
            return
        self._check()
        self.p.arm()

    def takeoff(self) -> None:
        if self._estopped:
            return
        self._check()
        self.p.take_off()

    def send_rc(self, roll: int, pitch: int, yaw: int, throttle: int) -> None:
        if self._estopped:
            return
        self._check()
        vals = [max(1000, min(2000, int(v))) for v in (roll, pitch, yaw, throttle)]
        lock = getattr(self.p, "_lock", None)
        if lock is not None:
            with lock:
                self._set_rc(*vals)
        else:
            self._set_rc(*vals)

    def _set_rc(self, roll, pitch, yaw, throttle):
        self.p.rcRoll, self.p.rcPitch, self.p.rcYaw, self.p.rcThrottle = roll, pitch, yaw, throttle

    def land(self) -> None:
        if self._estopped:
            return
        self._check()
        self.send_rc(1500, 1500, 1500, 1500)  # neutral sticks so we do not fight the auto-land
        self.p.land()

    def disarm(self) -> None:
        self._check()
        self.p.disarm()

    def emergency_stop(self) -> None:
        """Cut the motors. Never raises and never blocks on the link state."""
        self._estopped = True
        try:
            self.p.disarm()
        except Exception:
            pass


class PlutoAltitudeSource(PositionSource):
    """Altitude measurements (kind 'baro') from the drones' own telemetry."""

    def __init__(self, drones: Dict[int, PlutoDrone]):
        self.drones = drones

    def poll(self, t: float) -> List[Measurement]:
        out = []
        for d in self.drones.values():
            m = d.pop_altitude()
            if m is not None:
                out.append(m)
        return out

    def height_fn(self, drone_id: int) -> Optional[float]:
        return self.drones[drone_id].latest_height()
