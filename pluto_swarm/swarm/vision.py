"""External vision-based localisation (overhead camera + ArUco markers).

ASSUMPTIONS (confirm against what Drona Aviation provides - README "Open questions"):
  * one fixed camera sees the whole arena from above, roughly looking down;
  * each drone carries a flat ArUco marker on top (dictionary + id->drone map in config);
  * the intrinsic calibration (camera matrix + distortion) is known (chessboard calibration);
  * at least 4 reference points with known arena coordinates are visible (floor markers).

Pipeline: frame -> undistort -> detect markers -> marker centre pixel -> viewing ray ->
intersection with the horizontal plane at the drone's CURRENT HEIGHT -> arena (x, y).

Why the height matters (parallax): a marker 1 m above the floor, seen from a camera 3 m up,
appears 50% farther from the image centre than the point on the floor beneath it. A floor-only
pixel->metre map would therefore be wrong by tens of centimetres. We calibrate the camera POSE
from floor points, then intersect each ray with the plane at the drone's measured height.
"""
import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .interfaces import Measurement, PositionSource


@dataclass
class CameraModel:
    K: np.ndarray  # 3x3 intrinsics
    dist: np.ndarray  # distortion coefficients
    rvec: np.ndarray  # world->camera rotation (Rodrigues)
    tvec: np.ndarray  # world->camera translation
    reproj_rms_px: float = float("nan")
    ref_rms_m: float = float("nan")

    # ---------------------------------------------------------------- creation
    @classmethod
    def from_reference_points(cls, K, dist, pixels: np.ndarray, world_xyz: np.ndarray) -> "CameraModel":
        """Estimate the camera pose from >= 4 reference points with known arena coordinates
        (x, y, z; z = height of the marker centre above the floor, usually ~0)."""
        K = np.asarray(K, float)
        dist = np.asarray(dist, float).reshape(-1)
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        world_xyz = np.asarray(world_xyz, float).reshape(-1, 3)
        if len(pixels) < 4:
            raise ValueError("need at least 4 reference points")
        ok, rvec, tvec = cv2.solvePnP(world_xyz, pixels, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("camera pose estimation failed")
        m = cls(K, dist, rvec, tvec)
        proj = m.world_to_pixel(world_xyz)
        m.reproj_rms_px = float(np.sqrt(((proj - pixels) ** 2).sum(1).mean()))
        back = np.array([m.pixel_to_world(p, z=w[2]) for p, w in zip(pixels, world_xyz)])
        m.ref_rms_m = float(np.sqrt(((back - world_xyz[:, :2]) ** 2).sum(1).mean()))
        return m

    # --------------------------------------------------------------- geometry
    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def centre(self) -> np.ndarray:
        """Camera position in arena coordinates."""
        return (-self.R.T @ self.tvec.reshape(3)).reshape(3)

    def world_to_pixel(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, float).reshape(-1, 3)
        px, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, self.dist)
        return px.reshape(-1, 2)

    def pixel_to_world(self, pixel, z: float = 0.0) -> np.ndarray:
        """Arena (x, y) of the point at height z whose image is `pixel`."""
        p = np.asarray(pixel, float).reshape(1, 1, 2)
        n = cv2.undistortPoints(p, self.K, self.dist).reshape(2)
        d_cam = np.array([n[0], n[1], 1.0])
        d = self.R.T @ d_cam
        c = self.centre
        if abs(d[2]) < 1e-9:
            raise ValueError("viewing ray parallel to the plane")
        s = (z - c[2]) / d[2]
        if s <= 0:
            raise ValueError("plane is behind the camera")
        return (c + s * d)[:2]

    # --------------------------------------------------------------------- io
    def to_json(self, path: str):
        with open(path, "w") as f:
            json.dump(
                {
                    "K": self.K.tolist(), "dist": self.dist.tolist(),
                    "rvec": self.rvec.reshape(3).tolist(), "tvec": self.tvec.reshape(3).tolist(),
                    "reproj_rms_px": self.reproj_rms_px, "ref_rms_m": self.ref_rms_m,
                },
                f, indent=2,
            )

    @classmethod
    def from_json(cls, path: str) -> "CameraModel":
        with open(path) as f:
            d = json.load(f)
        return cls(np.array(d["K"]), np.array(d["dist"]), np.array(d["rvec"]).reshape(3, 1),
                   np.array(d["tvec"]).reshape(3, 1), d.get("reproj_rms_px", float("nan")), d.get("ref_rms_m", float("nan")))


def aruco_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


@dataclass
class FrameDiagnostics:
    detected_ids: List[int] = field(default_factory=list)
    unknown_ids: List[int] = field(default_factory=list)
    duplicate_ids: List[int] = field(default_factory=list)
    missing_drones: List[int] = field(default_factory=list)
    rejected: List[int] = field(default_factory=list)  # detections discarded as geometrically implausible


class ArucoTracker:
    """Detects the drones' markers in one frame and converts them to arena positions."""

    def __init__(
        self,
        camera: CameraModel,
        marker_to_drone: Dict[int, int],
        dictionary: str = "DICT_4X4_50",
        marker_height: float = 0.03,
        min_marker_px: float = 14.0,
        default_height: float = 1.0,
        arena_margin: float = 0.5,
        arena: Optional[Tuple[float, float, float, float]] = None,
    ):
        self.cam = camera
        self.map = dict(marker_to_drone)
        self.marker_height = marker_height
        self.min_marker_px = min_marker_px
        self.default_height = default_height
        self.arena = arena  # (xmin, xmax, ymin, ymax) for plausibility checks
        self.arena_margin = arena_margin
        self.detector = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary), cv2.aruco.DetectorParameters())

    def detect(
        self, frame: np.ndarray, stamp: float, heights: Optional[Dict[int, float]] = None
    ) -> Tuple[List[Measurement], FrameDiagnostics]:
        """heights: latest known height of each drone (m above floor); unknown -> default_height."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        diag = FrameDiagnostics()
        out: List[Measurement] = []
        if ids is None:
            diag.missing_drones = sorted(set(self.map.values()))
            return out, diag
        seen: Dict[int, int] = {}
        for c, mid in zip(corners, ids.reshape(-1)):
            mid = int(mid)
            diag.detected_ids.append(mid)
            if mid not in self.map:
                diag.unknown_ids.append(mid)
                continue
            seen[mid] = seen.get(mid, 0) + 1
        for c, mid in zip(corners, ids.reshape(-1)):
            mid = int(mid)
            if mid not in self.map:
                continue
            if seen[mid] > 1:  # the same id twice is ambiguous: use neither detection
                if mid not in diag.duplicate_ids:
                    diag.duplicate_ids.append(mid)
                continue
            pts = c.reshape(4, 2)
            side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
            if side < self.min_marker_px:  # too small to localise reliably
                diag.rejected.append(mid)
                continue
            drone = self.map[mid]
            z = (heights or {}).get(drone, self.default_height) + self.marker_height
            try:
                xy = self.cam.pixel_to_world(pts.mean(axis=0), z=z)
            except ValueError:
                diag.rejected.append(mid)
                continue
            if self.arena is not None:
                x0, x1, y0, y1 = self.arena
                m = self.arena_margin
                if not (x0 - m <= xy[0] <= x1 + m and y0 - m <= xy[1] <= y1 + m):
                    diag.rejected.append(mid)
                    continue
            out.append(Measurement(drone, stamp, x=float(xy[0]), y=float(xy[1]), kind="camera"))
        got = {m.drone_id for m in out}
        diag.missing_drones = sorted(set(self.map.values()) - got)
        return out, diag


class VisionPositionSource(PositionSource):
    """Adapts a frame provider (a camera thread) into the PositionSource the controller uses.

    frame_provider() returns the newest unseen (frame, capture_stamp) or None. The stamp must be
    on the same clock as the controller (already corrected for camera latency).
    height_fn(drone_id) returns the latest height of that drone or None."""

    def __init__(
        self,
        tracker: ArucoTracker,
        frame_provider: Callable[[], Optional[Tuple[np.ndarray, float]]],
        height_fn: Optional[Callable[[int], Optional[float]]] = None,
        max_frames_per_poll: int = 3,
    ):
        self.tracker, self.frames, self.height_fn = tracker, frame_provider, height_fn
        self.max_frames = max_frames_per_poll
        self.last_diag = FrameDiagnostics()
        self.frames_processed = 0

    def poll(self, t: float) -> List[Measurement]:
        out: List[Measurement] = []
        for _ in range(self.max_frames):
            item = self.frames()
            if item is None:
                break
            frame, stamp = item
            heights = {}
            if self.height_fn:
                for d in set(self.tracker.map.values()):
                    h = self.height_fn(d)
                    if h is not None:
                        heights[d] = h
            ms, self.last_diag = self.tracker.detect(frame, stamp, heights)
            out.extend(ms)
            self.frames_processed += 1
        return out


class CompositeSource(PositionSource):
    """Merge several sources (e.g. camera for x,y + on-board altitude for z)."""

    def __init__(self, *sources: PositionSource):
        self.sources = sources

    def poll(self, t: float) -> List[Measurement]:
        out: List[Measurement] = []
        for s in self.sources:
            out.extend(s.poll(t))
        out.sort(key=lambda m: m.stamp)
        return out


def calibrate_from_floor_markers(
    image: np.ndarray,
    K,
    dist,
    floor_markers: Dict[int, Tuple[float, float, float]],
    dictionary: str = "DICT_4X4_50",
    min_markers: int = 4,
) -> CameraModel:
    """Find the camera pose from an image of the EMPTY arena in which printed ArUco markers lie at
    known arena coordinates (floor_markers: id -> (x, y, z) of the marker centre).

    Raises if fewer than `min_markers` of them are visible, and reports the reprojection error
    in the returned model (check reproj_rms_px < ~1 px and ref_rms_m < ~1 cm before flying)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        raise RuntimeError("no markers found in the calibration image")
    pix, world = [], []
    for c, mid in zip(corners, ids.reshape(-1)):
        if int(mid) in floor_markers:
            pix.append(c.reshape(4, 2).mean(axis=0))
            world.append(floor_markers[int(mid)])
    if len(pix) < min_markers:
        raise RuntimeError(f"only {len(pix)} reference markers visible, need >= {min_markers}")
    return CameraModel.from_reference_points(K, dist, np.array(pix), np.array(world))


def calibrate_intrinsics(images, pattern=(9, 6), square: float = 0.025, min_views: int = 8):
    """Standard chessboard calibration. pattern = INNER corners (cols, rows); square = side in metres.
    Returns (K, dist, rms_reprojection_px, views_used). Use 15-25 views with the board at different
    positions, distances and tilts, covering the whole image (especially the corners)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square
    obj, img, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im in images:
        g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, pattern, None)
        if ok:
            img.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
            obj.append(objp)
    if len(obj) < min_views:
        raise RuntimeError(f"chessboard found in only {len(obj)} images, need >= {min_views}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return K, dist.reshape(-1), float(rms), len(obj)
