"""Camera frame grabbing on a background thread (always keeps only the NEWEST frame).

Frames are stamped on the controller's clock (time.monotonic) minus the configured capture
latency, so the estimator can compensate for delay. `capture_factory` is injectable for tests."""
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np


class CameraGrabber:
    def __init__(
        self,
        source="0",
        latency: float = 0.08,
        width: Optional[int] = None,
        height: Optional[int] = None,
        capture_factory: Optional[Callable[[], object]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.source, self.latency, self.clock = source, latency, clock
        self.width, self.height = width, height
        self._factory = capture_factory
        self._cap = None
        self._lock = threading.Lock()
        self._frame: Optional[Tuple[np.ndarray, float]] = None
        self._served = -1
        self._count = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.failures = 0

    def start(self):
        import cv2

        if self._factory is not None:
            self._cap = self._factory()
        else:
            src = int(self.source) if str(self.source).isdigit() else self.source
            self._cap = cv2.VideoCapture(src)
            if self.width:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self._cap.isOpened():
            raise ConnectionError(f"cannot open camera source {self.source!r}")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            now = self.clock()
            if not ok or frame is None:
                self.failures += 1
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = (frame, now - self.latency)
                self._count += 1

    def get_new(self) -> Optional[Tuple[np.ndarray, float]]:
        """Newest frame not yet returned, else None."""
        with self._lock:
            if self._frame is None or self._count == self._served:
                return None
            self._served = self._count
            return self._frame

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
