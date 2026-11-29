"""The only two contracts the swarm controller depends on.

* DroneInterface  - "hands": send stick commands to one drone.
* PositionSource  - "eyes": deliver position measurements from the camera/altitude sensor.

The simulator (swarm.sim) and the hardware adapters (swarm.hardware) both
implement these, so switching between them changes no controller code.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


@dataclass
class Measurement:
    """One position measurement. Unmeasured axes are NaN.

    kind 'camera' -> x, y valid (plan view, metres, common arena frame)
    kind 'baro'   -> z valid (height above ground, metres)
    `stamp` is the capture time (seconds, same clock as the controller).
    """

    drone_id: int
    stamp: float
    x: float = float("nan")
    y: float = float("nan")
    z: float = float("nan")
    kind: str = "camera"


class DroneInterface(ABC):
    """Stick-level control of one drone. Raises ConnectionError on a failed send."""

    drone_id: int

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def arm(self) -> None: ...

    @abstractmethod
    def send_rc(self, roll: int, pitch: int, yaw: int, throttle: int) -> None:
        """Stick values 1000..2000 (1500 = centred)."""

    def takeoff(self) -> None:
        """Firmware auto-takeoff (only needed when timing.takeoff_mode == 'firmware')."""
        raise NotImplementedError("this drone interface has no firmware takeoff")

    @abstractmethod
    def land(self) -> None:
        """Firmware landing (used for the final touch-down and for fail-safes)."""

    @abstractmethod
    def disarm(self) -> None: ...

    @abstractmethod
    def emergency_stop(self) -> None:
        """Cut the motors immediately."""


class PositionSource(ABC):
    @abstractmethod
    def poll(self, t: float) -> List[Measurement]:
        """Return all measurements that have arrived since the last call."""
