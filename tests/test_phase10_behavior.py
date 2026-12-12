from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import (
    BehaviorAnalyzer,
    KEYPOINT_LEFT_ANKLE,
    KEYPOINT_LEFT_HIP,
    KEYPOINT_LEFT_KNEE,
    KEYPOINT_LEFT_SHOULDER,
    KEYPOINT_LEFT_WRIST,
    KEYPOINT_RIGHT_HIP,
    KEYPOINT_RIGHT_SHOULDER,
    KEYPOINT_RIGHT_WRIST,
    draw_behaviors,
)
from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson
from utils.helpers import load_config


def _make_track(track_id: int, x: int, y: int) -> TrackedPerson:
    """Create a synthetic TrackedPerson standing at foot_point (x, y)."""
    return TrackedPerson(
        track_id=track_id,
        bbox=(float(x - 30), float(y - 160), float(x + 30), float(y)),
        confidence=0.90,
        center=(x, y - 80),
        foot_point=(x, y),
    )


def _upright_keypoints(x: float = 200.0, y_bottom: float = 300.0) -> np.ndarray:
    """Construct clean upright 17-keypoint COCO skeleton with arms down by hips."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[KEYPOINT_LEFT_SHOULDER] = [x - 15, y_bottom - 120, 0.9]
    kpts[KEYPOINT_RIGHT_SHOULDER] = [x + 15, y_bottom - 120, 0.9]
    kpts[KEYPOINT_LEFT_WRIST] = [x - 18, y_bottom - 70, 0.9]
    kpts[KEYPOINT_RIGHT_WRIST] = [x + 18, y_bottom - 70, 0.9]
    kpts[KEYPOINT_LEFT_HIP] = [x - 12, y_bottom - 75, 0.9]
    kpts[KEYPOINT_RIGHT_HIP] = [x + 12, y_bottom - 75, 0.9]
    kpts[KEYPOINT_LEFT_KNEE] = [x - 12, y_bottom - 38, 0.9]
    kpts[KEYPOINT_LEFT_ANKLE] = [x - 12, y_bottom, 0.9]
    return kpts


def test_standing_and_walking_temporal_classification():
    """Verify stationary person is Standing and moving person (>=25 px/s) is Walking."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    analyzer = BehaviorAnalyzer.from_config(cfg)

    # Standing still across 0.5s
    kpts = _upright_keypoints(200.0, 300.0)
    t0 = _make_track(1, 200, 300)
    st1 = analyzer.classify_person(t0, kpts, timestamp_sec=1.0)
    st2 = analyzer.classify_person(t0, kpts, timestamp_sec=1.5)
    assert st1.action == "Standing"
    assert st2.action == "Standing"

    # Walking right at 60 px/s (30 px in 0.5s)
    t_walk_1 = _make_track(2, 100, 300)
    t_walk_2 = _make_track(2, 130, 300)
    analyzer.classify_person(t_walk_1, _upright_keypoints(100.0, 300.0), timestamp_sec=1.0)
    st_walk = analyzer.classify_person(t_walk_2, _upright_keypoints(130.0, 300.0), timestamp_sec=1.5)
    assert st_walk.action == "Walking"
    assert st_walk.speed_px_per_sec >= 25.0


def test_reaching_hand_raised_classification():
    """Verify raised wrist above shoulder and lateral shelf reach both classify properly."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    analyzer = BehaviorAnalyzer.from_config(cfg)
    track = _make_track(3, 200, 300)

    # Vertical hand raise (wrist y < shoulder y - margin)
    kpts_up = _upright_keypoints(200.0, 300.0)
    kpts_up[KEYPOINT_LEFT_WRIST] = [180.0, 150.0, 0.9]  # Shoulder y = 180 -> 30 px higher
    st_up = analyzer.classify_person(track, kpts_up, timestamp_sec=1.0)
    assert st_up.action == "Reaching / Hand Raised"

    # Lateral reach at upper torso height (wrist extended sideways > 1.15 * shoulder_span)
    kpts_side = _upright_keypoints(200.0, 300.0)
    kpts_side[KEYPOINT_RIGHT_WRIST] = [265.0, 190.0, 0.9]  # Shoulder x = 215 -> +50 px lateral
    st_side = analyzer.classify_person(track, kpts_side, timestamp_sec=1.5)
    assert st_side.action == "Reaching / Hand Raised"


def test_sitting_or_crouching_classification():
    """Verify bent-knee / compressed hip-knee posture classifies as Sitting / Crouching."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    analyzer = BehaviorAnalyzer.from_config(cfg)
    track = _make_track(4, 200, 300)

    kpts_sit = _upright_keypoints(200.0, 300.0)
    # Raise knee nearly level with hip and tuck ankle back (sitting/crouching)
    kpts_sit[KEYPOINT_LEFT_HIP] = [188.0, 235.0, 0.9]
    kpts_sit[KEYPOINT_LEFT_KNEE] = [215.0, 240.0, 0.9]   # thigh_dy = 5 < 0.45 * 55
    kpts_sit[KEYPOINT_LEFT_ANKLE] = [195.0, 285.0, 0.9]

    st_sit = analyzer.classify_person(track, kpts_sit, timestamp_sec=1.0)
    assert st_sit.action == "Sitting / Crouching"


def test_dynamic_behavior_updates_on_real_video_window():
    """Verify real crowded video segment recognizes at least two distinct behaviors dynamically."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    analyzer = BehaviorAnalyzer.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    cap.set(cv2.CAP_PROP_POS_FRAMES, 2480)

    observed_actions: set[str] = set()
    last_frame = None
    last_tracks = []
    last_states = {}

    for offset in range(75):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 3 != 0:
            continue
        t_sec = (2480 + offset) / fps
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        _poses, states = analyzer.update(frame, tracks, timestamp_sec=t_sec)
        for st in states.values():
            observed_actions.add(st.action)
        last_frame = frame
        last_tracks = tracks
        last_states = states

    cap.release()
    assert len(observed_actions) >= 2
    rendered = draw_behaviors(last_frame, last_tracks, last_states)
    assert rendered.shape == last_frame.shape
