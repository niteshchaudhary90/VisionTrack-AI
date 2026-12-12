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
from zone_analytics import PolygonZone, ZoneAnalytics, draw_trajectories


def _make_track(track_id: int, cx: int, cy: int) -> TrackedPerson:
    """Create a synthetic TrackedPerson at the specified center (cx, cy)."""
    return TrackedPerson(
        track_id=track_id,
        bbox=(float(cx - 25), float(cy - 60), float(cx + 25), float(cy + 60)),
        confidence=0.90,
        center=(cx, cy),
        foot_point=(cx, cy + 60),
    )


def test_trajectory_records_bounded_center_history_and_cleans_stale_ids():
    """Verify trails respect trajectory_max_len and remove expired inactive IDs."""
    zone_a = PolygonZone("Zone A", np.array([[0, 0], [500, 0], [500, 400], [0, 400]]))
    za = ZoneAnalytics(
        zones=[zone_a],
        exit_grace_sec=1.0,
        trajectory_max_len=10,
        trajectory_smooth_alpha=0.6,
    )

    for step in range(15):
        res = za.update([_make_track(1, 50 + step * 10, 200)], timestamp_sec=step * 0.2)

    trail = res["trajectories"][1]
    assert len(trail) == 10
    assert trail[0][0] < trail[-1][0]  # Moving steadily to the right

    # After track disappears beyond exit_grace_sec, trail is purged cleanly
    res_after = za.update([], timestamp_sec=5.0)
    assert res_after["trajectories"] == {}


def test_ema_smoothing_reduces_center_jitter():
    """Verify EMA smoothing dampens frame-to-frame bounding box center oscillation."""
    zone_a = PolygonZone("Zone A", np.array([[0, 0], [500, 0], [500, 400], [0, 400]]))
    za = ZoneAnalytics(zones=[zone_a], trajectory_max_len=20, trajectory_smooth_alpha=0.5)

    # Alternate raw y between 190 and 210 (+/-10 px jitter)
    raw_ys = [190, 210, 190, 210, 190, 210]
    for idx, y in enumerate(raw_ys):
        res = za.update([_make_track(3, 200, y)], timestamp_sec=idx * 0.1)

    smoothed_ys = [pt[1] for pt in res["trajectories"][3]]
    # After initial step, smoothed points stay strictly tighter than +/-10 px raw swings
    assert max(smoothed_ys[1:]) < 210
    assert min(smoothed_ys[1:]) > 190


def test_draw_trajectories_renders_smooth_paths_on_real_video():
    """Verify real video walking segment accumulates multi-point trails and draws cleanly."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    za = ZoneAnalytics.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1200)

    last_frame = None
    last_tracks = []
    last_state = None
    for offset in range(90):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 6 != 0:
            continue
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        last_state = za.update(tracks, timestamp_sec=(1200 + offset) / fps)
        last_frame = frame
        last_tracks = tracks

    cap.release()
    assert any(len(pts) >= 5 for pts in last_state["trajectories"].values())

    drawn = draw_trajectories(last_frame, last_tracks, last_state["trajectories"])
    assert drawn.shape == last_frame.shape
    assert not np.array_equal(drawn, last_frame)
