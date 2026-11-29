"""Vision pipeline tests on SYNTHETIC images (no real camera involved).

A top-down pinhole camera is simulated; ArUco markers are rendered at the exact projected
pixel positions. This proves the geometry and the bookkeeping (ids, missing/duplicate/unknown
markers, parallax) - NOT real-world detection performance (lighting, blur, motion), which has
to be measured with the real camera."""
import cv2
import numpy as np
import pytest

from swarm.vision import ArucoTracker, CameraModel, VisionPositionSource, aruco_dictionary

W, H = 1920, 1080
F = 1000.0  # wide lens: the arena (and its walls) must be visible at the highest flying height
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
DIST = np.zeros(5)
CAM_POS = np.array([1.5, 1.5, 3.0])  # above the arena centre, 3 m up


def true_camera() -> CameraModel:
    # looking straight down: camera x axis = world +x, camera y axis = world -y... (image y down)
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])  # world->camera
    rvec = cv2.Rodrigues(R)[0]
    tvec = -R @ CAM_POS
    return CameraModel(K, DIST, rvec, tvec.reshape(3, 1))


def render(cam: CameraModel, markers: dict, side_m=0.08, dictionary="DICT_4X4_50", noise=0.0, seed=0):
    """markers: {marker_id: (x, y, z)} world position of marker CENTRE."""
    img = np.full((H, W), 200, np.uint8)
    d = aruco_dictionary(dictionary)
    for mid, xyz in markers.items():
        px = cam.world_to_pixel(np.array(xyz))[0]
        depth = CAM_POS[2] - xyz[2]
        side_px = int(round(F * side_m / depth))
        m = cv2.aruco.generateImageMarker(d, mid, side_px)
        m = cv2.copyMakeBorder(m, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        s = m.shape[0]
        x0, y0 = int(round(px[0] - s / 2)), int(round(px[1] - s / 2))
        img[y0 : y0 + s, x0 : x0 + s] = m
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def floor_calibrated_camera() -> CameraModel:
    """Estimate the pose from 4 floor reference points, as would be done in the arena."""
    truth = true_camera()
    world = np.array([[0.2, 0.2, 0], [2.8, 0.2, 0], [2.8, 2.8, 0], [0.2, 2.8, 0], [1.5, 1.5, 0.0]])
    pix = truth.world_to_pixel(world)
    pix += np.random.default_rng(1).normal(0, 0.3, pix.shape)  # sub-pixel picking error
    return CameraModel.from_reference_points(K, DIST, pix, world)


def test_calibration_recovers_pose():
    cam = floor_calibrated_camera()
    assert np.allclose(cam.centre, CAM_POS, atol=0.03)
    assert cam.reproj_rms_px < 1.0
    assert cam.ref_rms_m < 0.01


def test_pixel_to_world_handles_height_parallax():
    cam = floor_calibrated_camera()
    truth = true_camera()
    p = np.array([2.6, 0.4, 1.2])  # far from the camera axis AND high up
    px = truth.world_to_pixel(p)[0]
    right = cam.pixel_to_world(px, z=1.2)
    wrong_floor_only = cam.pixel_to_world(px, z=0.0)
    assert np.linalg.norm(right - p[:2]) < 0.01
    assert np.linalg.norm(wrong_floor_only - p[:2]) > 0.3  # ignoring height is badly wrong


def test_tracker_localises_all_drones_with_correct_ids():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0, 11: 1, 12: 2, 13: 3}, marker_height=0.0)
    pos = {10: (0.9, 1.5, 1.0), 11: (1.5, 2.1, 0.7), 12: (2.1, 1.5, 1.3), 13: (1.5, 0.9, 1.0)}
    img = render(true_camera(), pos, noise=3.0)
    ms, diag = tracker.detect(img, 5.0, heights={0: 1.0, 1: 0.7, 2: 1.3, 3: 1.0})
    assert not diag.missing_drones and not diag.unknown_ids
    by = {m.drone_id: m for m in ms}
    for mid, drone in {10: 0, 11: 1, 12: 2, 13: 3}.items():
        err = np.hypot(by[drone].x - pos[mid][0], by[drone].y - pos[mid][1])
        assert err < 0.015, (drone, err)
        assert by[drone].stamp == 5.0 and by[drone].kind == "camera"


def test_missing_unknown_and_duplicate_markers_are_reported():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0, 11: 1, 12: 2}, marker_height=0.0)
    img = render(true_camera(), {10: (0.9, 1.5, 1.0), 11: (1.5, 2.1, 1.0), 40: (2.2, 0.8, 1.0)})
    ms, diag = tracker.detect(img, 0.0, heights={0: 1.0, 1: 1.0})
    assert diag.missing_drones == [2]
    assert diag.unknown_ids == [40]
    assert {m.drone_id for m in ms} == {0, 1}
    # same id visible twice -> ambiguous -> neither used
    img2 = render(true_camera(), {10: (0.9, 1.5, 1.0), 11: (1.5, 2.1, 1.0)})
    img2 = np.maximum(img2, render(true_camera(), {10: (2.4, 0.6, 1.0)}) - 0)  # second copy of id 10
    img2 = np.minimum(img2, 255)
    ms2, diag2 = tracker.detect(img2, 0.0, heights={0: 1.0, 1: 1.0})
    assert 10 in diag2.duplicate_ids
    assert 0 not in {m.drone_id for m in ms2}


def test_empty_frame_reports_everyone_missing():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0, 11: 1})
    ms, diag = tracker.detect(np.full((H, W), 200, np.uint8), 0.0)
    assert ms == [] and diag.missing_drones == [0, 1]


def test_too_small_marker_is_rejected():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0}, marker_height=0.0, min_marker_px=200)
    img = render(true_camera(), {10: (1.5, 1.5, 1.0)})
    ms, diag = tracker.detect(img, 0.0, heights={0: 1.0})
    assert ms == [] and diag.rejected == [10]


def test_implausible_position_outside_arena_rejected():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0}, marker_height=0.0, arena=(0.0, 3.0, 0.0, 3.0), arena_margin=0.2)
    # a marker far outside the arena (e.g. a stray marker with the same id on the wall)
    img = render(true_camera(), {10: (3.9, 1.5, 0.0)})
    ms, diag = tracker.detect(img, 0.0, heights={0: 0.0})
    assert ms == [] and diag.rejected == [10]


def test_height_error_causes_bounded_position_error():
    """Documents the sensitivity: a 10 cm altitude error at 1.2 m off-axis costs ~ this much xy error."""
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0}, marker_height=0.0)
    p = (2.4, 0.8, 1.0)
    img = render(true_camera(), {10: p})
    ms, _ = tracker.detect(img, 0.0, heights={0: 1.1})  # 10 cm wrong
    err = np.hypot(ms[0].x - p[0], ms[0].y - p[1])
    assert 0.01 < err < 0.12


def test_vision_source_feeds_controller_interface():
    cam = floor_calibrated_camera()
    tracker = ArucoTracker(cam, {10: 0, 11: 1}, marker_height=0.0)
    img = render(true_camera(), {10: (0.9, 1.5, 1.0), 11: (1.5, 2.1, 1.0)})
    frames = [(img, 1.0), (img, 1.1)]
    src = VisionPositionSource(tracker, lambda: frames.pop(0) if frames else None, height_fn=lambda d: 1.0)
    out = src.poll(1.2)
    assert len(out) == 4 and src.frames_processed == 2
    assert src.poll(1.3) == []


def test_camera_json_roundtrip(tmp_path):
    cam = floor_calibrated_camera()
    p = tmp_path / "cam.json"
    cam.to_json(str(p))
    cam2 = CameraModel.from_json(str(p))
    px = true_camera().world_to_pixel(np.array([2.0, 1.0, 1.0]))[0]
    assert np.allclose(cam.pixel_to_world(px, 1.0), cam2.pixel_to_world(px, 1.0), atol=1e-9)


def test_automatic_calibration_from_floor_markers():
    from swarm.vision import calibrate_from_floor_markers

    floor = {20: (0.4, 0.4, 0.0), 21: (2.6, 0.4, 0.0), 22: (2.6, 2.6, 0.0), 23: (0.4, 2.6, 0.0), 24: (1.5, 1.5, 0.0)}  # ids must exist in DICT_4X4_50 (0-49)
    img = render(true_camera(), floor, side_m=0.12, noise=2.0)
    cam = calibrate_from_floor_markers(img, K, DIST, floor)
    assert np.allclose(cam.centre, CAM_POS, atol=0.03)
    assert cam.ref_rms_m < 0.01
    # and the calibrated camera then localises a flying marker correctly (height-aware)
    tracker = ArucoTracker(cam, {10: 0}, marker_height=0.0)
    p = (2.0, 2.2, 1.1)
    ms, _ = tracker.detect(render(true_camera(), {10: p}), 0.0, heights={0: 1.1})
    assert np.hypot(ms[0].x - p[0], ms[0].y - p[1]) < 0.02


def test_calibration_fails_loudly_with_too_few_markers():
    from swarm.vision import calibrate_from_floor_markers

    floor = {20: (0.4, 0.4, 0.0), 21: (2.6, 0.4, 0.0)}
    img = render(true_camera(), floor, side_m=0.12)
    with pytest.raises(RuntimeError):
        calibrate_from_floor_markers(img, K, DIST, floor)
    with pytest.raises(RuntimeError):
        calibrate_from_floor_markers(np.full((H, W), 200, np.uint8), K, DIST, floor)


def test_camera_grabber_returns_only_new_frames_with_latency_stamp():
    import time as _t

    from swarm.camera import CameraGrabber

    class Cap:
        def __init__(self):
            self.n = 0

        def isOpened(self):
            return True

        def read(self):
            _t.sleep(0.01)
            self.n += 1
            return True, np.full((4, 4), self.n % 255, np.uint8)

        def release(self):
            pass

    g = CameraGrabber(latency=0.1, capture_factory=Cap)
    g.start()
    first = None
    t0 = _t.monotonic()
    while first is None and _t.monotonic() - t0 < 1:
        first = g.get_new()
    assert first is not None and first[1] <= _t.monotonic() - 0.1 + 0.02
    seen = [first[0][0, 0]]
    for _ in range(50):
        _t.sleep(0.01)
        f = g.get_new()
        if f is not None:
            seen.append(f[0][0, 0])
    g.stop()
    assert len(seen) == len(set(seen)) and len(seen) > 3  # never the same frame twice


def test_camera_grabber_reports_unopenable_source():
    from swarm.camera import CameraGrabber

    class Closed:
        def isOpened(self):
            return False

    with pytest.raises(ConnectionError):
        CameraGrabber(capture_factory=Closed).start()


def test_intrinsic_calibration_recovers_focal_length_from_synthetic_chessboards():
    from swarm.vision import calibrate_intrinsics

    cols, rows, sq_px, sq_m = 10, 7, 60, 0.04  # 10x7 squares -> 9x6 inner corners
    board = np.zeros((rows * sq_px, cols * sq_px), np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[r * sq_px : (r + 1) * sq_px, c * sq_px : (c + 1) * sq_px] = 255
    board = cv2.copyMakeBorder(board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    px_to_m = np.array([[sq_m / sq_px, 0, -60 * sq_m / sq_px], [0, sq_m / sq_px, -60 * sq_m / sq_px], [0, 0, 1.0]])
    Ktrue = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    rng = np.random.default_rng(3)
    views = []
    for _ in range(16):
        rvec = rng.uniform(-0.45, 0.45, 3)
        R = cv2.Rodrigues(rvec)[0]
        t = np.array([rng.uniform(-0.15, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.7, 1.1)]) - R @ np.array([0.18, 0.12, 0])
        Hm = Ktrue @ np.column_stack([R[:, 0], R[:, 1], t]) @ px_to_m
        views.append(cv2.warpPerspective(board, Hm, (1280, 720), borderValue=255))
    K, dist, rms, used = calibrate_intrinsics(views, pattern=(9, 6), square=sq_m)
    assert used >= 12 and rms < 1.0
    assert K[0, 0] == pytest.approx(900, rel=0.03) and K[1, 1] == pytest.approx(900, rel=0.03)
    assert abs(K[0, 2] - 640) < 15 and abs(K[1, 2] - 360) < 15


def test_intrinsic_calibration_refuses_too_few_views():
    from swarm.vision import calibrate_intrinsics

    with pytest.raises(RuntimeError):
        calibrate_intrinsics([np.full((100, 100), 128, np.uint8)] * 3)
