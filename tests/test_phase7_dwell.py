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
from zone_analytics import PolygonZone, ZoneAnalytics, draw_dwell_labels


def _make_track(track_id: int, foot_x: int, foot_y: int) -> TrackedPerson:
    """Create a synthetic TrackedPerson centered above the specified foot_point."""
    return TrackedPerson(
        track_id=track_id,
        bbox=(float(foot_x - 25), float(foot_y - 120), float(foot_x + 25), float(foot_y)),
        confidence=0.90,
        center=(foot_x, foot_y - 60),
        foot_point=(foot_x, foot_y),
    )


def test_single_visit_dwell_time_calculation():
    """Verify live active dwell and EXIT event dwell_time_sec for one visit."""
    zone_a = PolygonZone(
        name="Zone A",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    za = ZoneAnalytics(zones=[zone_a], exit_grace_sec=1.5, exit_debounce_sec=0.0)

    za.update([_make_track(1, 150, 150)], timestamp_sec=2.0)  # Enter at 2.0s
    res_mid = za.update([_make_track(1, 155, 155)], timestamp_sec=6.5)
    assert res_mid["active_dwell"][1]["Zone A"] == 4.5

    res_exit = za.update([_make_track(1, 250, 150)], timestamp_sec=10.0)
    assert len(res_exit["events"]) == 1
    assert res_exit["events"][0].event_type == "EXIT"
    assert res_exit["events"][0].dwell_time_sec == 8.0
    assert za.get_dwell_summary()[1]["Zone A"] == 8.0


def test_cumulative_dwell_time_across_reentry():
    """Verify cumulative dwell adds across multiple visits and does not tick while outside."""
    zone_a = PolygonZone(
        name="Zone A",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    za = ZoneAnalytics(zones=[zone_a], exit_grace_sec=1.5, exit_debounce_sec=0.0)

    # Visit 1: 2.0s -> 7.0s (5.0s)
    za.update([_make_track(4, 150, 150)], timestamp_sec=2.0)
    za.update([_make_track(4, 260, 150)], timestamp_sec=7.0)

    # Outside: 7.0s -> 12.0s (cumulative remains 5.0s)
    res_out = za.update([_make_track(4, 260, 150)], timestamp_sec=10.0)
    assert res_out["active_dwell"][4] == {}
    assert za.get_cumulative_dwell(4, "Zone A", current_time_sec=10.0) == 5.0

    # Visit 2: re-enter at 12.0s -> check at 16.0s (5.0 + 4.0 = 9.0s) -> exit at 18.0s (11.0s)
    res_reenter = za.update([_make_track(4, 150, 150)], timestamp_sec=12.0)
    assert res_reenter["events"][0].event_type == "ENTER"
    assert res_reenter["events"][0].dwell_time_sec == 5.0

    res_visit2 = za.update([_make_track(4, 160, 160)], timestamp_sec=16.0)
    assert res_visit2["active_dwell"][4]["Zone A"] == 9.0

    res_exit2 = za.update([_make_track(4, 260, 150)], timestamp_sec=18.0)
    assert res_exit2["events"][0].dwell_time_sec == 11.0
    assert za.get_dwell_summary()[4]["Zone A"] == 11.0


def test_dwell_tracked_independently_per_zone():
    """Verify moving from Zone A to Zone B accumulates separate dwell timers per zone."""
    zone_a = PolygonZone("Zone A", np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))
    zone_b = PolygonZone("Zone B", np.array([[200, 0], [300, 0], [300, 100], [200, 100]]))
    za = ZoneAnalytics(zones=[zone_a, zone_b], exit_debounce_sec=0.0)

    za.update([_make_track(9, 50, 50)], timestamp_sec=1.0)    # Enter A
    za.update([_make_track(9, 250, 50)], timestamp_sec=5.0)   # Exit A (+4.0s), Enter B
    za.update([_make_track(9, 350, 50)], timestamp_sec=11.0)  # Exit B (+6.0s)

    summary = za.get_dwell_summary()
    assert summary[9]["Zone A"] == 4.0
    assert summary[9]["Zone B"] == 6.0


def test_dwell_calculation_on_real_video_segment():
    """Verify real tracked shopper accumulates realistic multi-second dwell time in Zone B."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    za = ZoneAnalytics.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    cap.set(cv2.CAP_PROP_POS_FRAMES, 500)

    last_t = 500 / fps
    last_frame = None
    last_tracks = []
    last_state = None
    for offset in range(720):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 6 != 0:
            continue
        last_t = (500 + offset) / fps
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        last_state = za.update(tracks, timestamp_sec=last_t)
        last_frame = frame
        last_tracks = tracks

    cap.release()
    za.finalize(last_t)

    summary = za.get_dwell_summary()
    assert len(summary) >= 1
    max_dwell = max(val for zmap in summary.values() for val in zmap.values())
    assert max_dwell >= 8.0

    rendered = draw_dwell_labels(last_frame, last_tracks, last_state["active_dwell"])
    assert rendered.shape == last_frame.shape
