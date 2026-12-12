from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BehaviorAnalyzer, KEYPOINT_LEFT_WRIST
from detection import PersonDetector
from tests.test_phase10_behavior import _make_track, _upright_keypoints
from tracking import PersonTracker
from utils.helpers import load_config
from zone_analytics import ZoneAnalytics


def test_loitering_threshold_configurable_and_triggers_once():
    """Verify loitering flags exactly once when zone dwell meets configurable threshold."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    analyzer = BehaviorAnalyzer.from_config(cfg)
    assert analyzer.loitering_threshold_sec == 15.0

    track = _make_track(12, 200, 300)
    kpts = _upright_keypoints(200.0, 300.0)

    # Just below 15.0s threshold -> Standing, not loitering
    st_before = analyzer.classify_person(
        track,
        kpts,
        timestamp_sec=14.9,
        zone_dwell_map={"Zone A - Gaming Table": 14.9},
    )
    assert st_before.is_loitering is False
    assert st_before.loitering_triggered is False
    assert st_before.action == "Standing"

    # Crosses 15.0s threshold -> Loitering, triggered=True once
    st_cross = analyzer.classify_person(
        track,
        kpts,
        timestamp_sec=15.0,
        zone_dwell_map={"Zone A - Gaming Table": 15.0},
    )
    assert st_cross.is_loitering is True
    assert st_cross.loitering_triggered is True
    assert st_cross.loitering_zone == "Zone A - Gaming Table"
    assert st_cross.action == "Loitering"

    # Subsequent frame still loitering, but loitering_triggered does not re-fire
    st_after = analyzer.classify_person(
        track,
        kpts,
        timestamp_sec=16.0,
        zone_dwell_map={"Zone A - Gaming Table": 16.0},
    )
    assert st_after.is_loitering is True
    assert st_after.loitering_triggered is False


def test_loitering_preserves_reaching_pose_action():
    """Verify reaching while exceeding dwell threshold retains Reaching action + is_loitering flag."""
    analyzer = BehaviorAnalyzer(loitering_threshold_sec=5.0)
    track = _make_track(15, 200, 300)
    kpts_reach = _upright_keypoints(200.0, 300.0)
    kpts_reach[KEYPOINT_LEFT_WRIST] = [180.0, 140.0, 0.9]  # Hand raised

    st = analyzer.classify_person(
        track,
        kpts_reach,
        timestamp_sec=6.0,
        zone_dwell_map={"Zone B - Cashier / Restricted": 6.5},
    )
    assert st.action == "Reaching / Hand Raised"
    assert st.is_loitering is True
    assert st.loitering_triggered is True


def test_loitering_detection_on_real_video_segment():
    """Verify real video shopper exceeding 15.0s dwell in Zone B triggers Loitering alert."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    za = ZoneAnalytics.from_config(cfg)
    behavior = BehaviorAnalyzer.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    cap.set(cv2.CAP_PROP_POS_FRAMES, 500)

    triggered_count = 0
    for offset in range(1200):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 6 != 0:
            continue
        t_sec = (500 + offset) / fps
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        zone_state = za.update(tracks, timestamp_sec=t_sec)
        _poses, states = behavior.update(
            frame,
            tracks,
            timestamp_sec=t_sec,
            active_dwell=zone_state["active_dwell"],
        )
        triggered_count += sum(1 for st in states.values() if st.loitering_triggered)

    cap.release()
    assert triggered_count >= 1
