from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson
from utils.helpers import load_config
from zone_analytics import PolygonZone, ZoneAnalytics


def _make_track(track_id: int, foot_x: int, foot_y: int) -> TrackedPerson:
    """Create a synthetic TrackedPerson centered above the specified foot_point."""
    return TrackedPerson(
        track_id=track_id,
        bbox=(float(foot_x - 25), float(foot_y - 120), float(foot_x + 25), float(foot_y)),
        confidence=0.90,
        center=(foot_x, foot_y - 60),
        foot_point=(foot_x, foot_y),
    )


def test_zone_entry_and_exit_events_with_timestamps():
    """Verify ENTER and EXIT events emit accurately when a person crosses polygon edges."""
    zone_a = PolygonZone(
        name="Zone A",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    za = ZoneAnalytics(zones=[zone_a], exit_grace_sec=1.5, exit_debounce_sec=0.0)

    # Frame at t=1.0s: outside Zone A
    res1 = za.update([_make_track(1, 50, 150)], timestamp_sec=1.0)
    assert res1["events"] == []
    assert res1["zone_counts"] == {"Zone A": 0}

    # Frame at t=2.0s: walks inside Zone A -> ENTER
    res2 = za.update([_make_track(1, 150, 150)], timestamp_sec=2.0)
    assert len(res2["events"]) == 1
    assert res2["events"][0].event_type == "ENTER"
    assert res2["events"][0].track_id == 1
    assert res2["events"][0].zone == "Zone A"
    assert res2["events"][0].timestamp == "00:00:02.00"
    assert res2["zone_counts"] == {"Zone A": 1}

    # Frame at t=4.0s: still inside Zone A -> no duplicate ENTER
    res3 = za.update([_make_track(1, 160, 160)], timestamp_sec=4.0)
    assert res3["events"] == []

    # Frame at t=5.5s: walks outside Zone A -> EXIT
    res4 = za.update([_make_track(1, 250, 150)], timestamp_sec=5.5)
    assert len(res4["events"]) == 1
    assert res4["events"][0].event_type == "EXIT"
    assert res4["events"][0].timestamp == "00:00:05.50"
    assert res4["zone_counts"] == {"Zone A": 0}


def test_boundary_jitter_debounce_prevents_flicker():
    """Verify brief edge jitter (< exit_debounce_sec) does not emit false EXIT/ENTER."""
    zone_a = PolygonZone(
        name="Zone A",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    za = ZoneAnalytics(zones=[zone_a], exit_grace_sec=1.5, exit_debounce_sec=0.5)

    za.update([_make_track(2, 150, 150)], timestamp_sec=1.0)  # ENTER

    # Steps just outside edge for 0.2s (< 0.5s debounce), then steps back inside
    res_jitter = za.update([_make_track(2, 202, 150)], timestamp_sec=1.2)
    assert res_jitter["events"] == []
    res_back = za.update([_make_track(2, 198, 150)], timestamp_sec=1.35)
    assert res_back["events"] == []

    # Truly leaves zone at t=2.0s and remains outside at t=2.55s (>= 0.5s debounce)
    assert za.update([_make_track(2, 250, 150)], timestamp_sec=2.0)["events"] == []
    res_exit = za.update([_make_track(2, 260, 150)], timestamp_sec=2.55)
    assert len(res_exit["events"]) == 1
    assert res_exit["events"][0].event_type == "EXIT"
    assert res_exit["events"][0].timestamp == "00:00:02.00"


def test_zone_grace_period_prevents_occlusion_flicker_and_closes_stale_tracks():
    """Verify brief disappearance does not spam EXIT, while > grace emits EXIT at last seen time."""
    zone_a = PolygonZone(
        name="Zone A",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    za = ZoneAnalytics(zones=[zone_a], exit_grace_sec=1.5, exit_debounce_sec=0.5)

    za.update([_make_track(7, 150, 150)], timestamp_sec=1.0)  # ENTER

    # Disappear briefly for 0.8s (< 1.5s grace): should NOT emit EXIT
    res_occ = za.update([], timestamp_sec=1.8)
    assert res_occ["events"] == []

    # Reappear inside Zone A at t=2.0s: should NOT emit duplicate ENTER
    res_back = za.update([_make_track(7, 155, 155)], timestamp_sec=2.0)
    assert res_back["events"] == []

    # Disappear permanently; at t=3.6s (1.6s > 1.5s grace since t=2.0s), emits EXIT at t=2.0s
    res_stale = za.update([], timestamp_sec=3.6)
    assert len(res_stale["events"]) == 1
    assert res_stale["events"][0].event_type == "EXIT"
    assert res_stale["events"][0].track_id == 7
    assert res_stale["events"][0].timestamp == "00:00:02.00"


def test_zone_entry_detection_on_real_video_segment():
    """Verify real people entering store aisles trigger valid Zone ENTER events."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    za = ZoneAnalytics.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    cap.set(cv2.CAP_PROP_POS_FRAMES, 500)

    for offset in range(240):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 6 != 0:
            continue
        t_sec = (500 + offset) / fps
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        za.update(tracks, timestamp_sec=t_sec)

    cap.release()
    enter_events = [e for e in za.event_history if e.event_type == "ENTER"]
    assert len(enter_events) >= 1
    assert any(e.zone in {"Zone A - Gaming Table", "Zone B - Cashier / Restricted"} for e in enter_events)
