from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import PersonDetector
from tracking import PersonTracker, draw_tracks
from utils.helpers import load_config


def test_tracker_handles_empty_detections():
    """Verify tracker handles zero detections safely without crashing."""
    tracker = PersonTracker()
    empty_boxes = np.empty((0, 4), dtype=np.float32)
    empty_conf = np.empty((0,), dtype=np.float32)

    tracks = tracker.update((empty_boxes, empty_conf))
    assert tracks == []


def test_tracker_retains_ids_for_moving_people():
    """Verify two steadily moving people keep identical Track IDs across frames."""
    tracker = PersonTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50)

    initial_ids = None
    for step in range(15):
        shift = step * 8.0
        boxes = np.array(
            [
                [100.0 + shift, 100.0, 160.0 + shift, 260.0],
                [400.0 - shift, 120.0, 460.0 - shift, 280.0],
            ],
            dtype=np.float32,
        )
        confs = np.array([0.88, 0.84], dtype=np.float32)
        tracks = tracker.update((boxes, confs))

        assert len(tracks) == 2
        ids = [t.track_id for t in tracks]
        if initial_ids is None:
            initial_ids = ids
        else:
            assert ids == initial_ids


def test_tracker_recovers_id_after_full_brief_occlusion():
    """Verify a person retains the same Track ID after disappearing for 10 frames."""
    tracker = PersonTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.15,
        new_track_thresh=0.50,
        track_buffer=30,
    )

    # Phase A: Person walks right at +6 px/frame for 10 frames
    recorded_id = None
    for step in range(10):
        x1 = 100.0 + step * 6.0
        boxes = np.array([[x1, 100.0, x1 + 60.0, 260.0]], dtype=np.float32)
        confs = np.array([0.90], dtype=np.float32)
        tracks = tracker.update((boxes, confs))
        assert len(tracks) == 1
        if recorded_id is None:
            recorded_id = tracks[0].track_id
        else:
            assert tracks[0].track_id == recorded_id

    # Phase B: Complete occlusion for 10 frames (0 detections -> track kept in lost_stracks)
    empty_boxes = np.empty((0, 4), dtype=np.float32)
    empty_conf = np.empty((0,), dtype=np.float32)
    for _ in range(10):
        tracks = tracker.update((empty_boxes, empty_conf))
        assert tracks == []

    # Phase C: Person emerges at predicted position (step 20 -> x1 = 220) with clear detection
    for step in range(20, 25):
        x1 = 100.0 + step * 6.0
        boxes = np.array([[x1, 100.0, x1 + 60.0, 260.0]], dtype=np.float32)
        confs = np.array([0.85], dtype=np.float32)
        tracks = tracker.update((boxes, confs))
        assert len(tracks) == 1
        assert tracks[0].track_id == recorded_id


def test_tracker_retains_id_during_partial_occlusion_low_confidence():
    """Verify ByteTrack Stage-2 association retains ID when confidence drops (0.28 < high thresh)."""
    tracker = PersonTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.15,
        new_track_thresh=0.50,
        track_buffer=30,
    )

    recorded_id = None
    for step in range(10):
        x1 = 100.0 + step * 4.0
        boxes = np.array([[x1, 100.0, x1 + 60.0, 260.0]], dtype=np.float32)
        confs = np.array([0.90], dtype=np.float32)
        tracks = tracker.update((boxes, confs))
        assert len(tracks) == 1
        if recorded_id is None:
            recorded_id = tracks[0].track_id

    # Confidence drops to 0.28 during partial occlusion (below 0.45 high thresh, above 0.15 low thresh)
    for step in range(10, 20):
        x1 = 100.0 + step * 4.0
        boxes = np.array([[x1, 100.0, x1 + 60.0, 260.0]], dtype=np.float32)
        confs = np.array([0.28], dtype=np.float32)
        tracks = tracker.update((boxes, confs))
        assert len(tracks) == 1
        assert tracks[0].track_id == recorded_id


def test_tracker_integration_on_crowded_video_segment():
    """Verify detection + ByteTrack retain persistent IDs on real crowded indoor video."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1940)

    all_frame_ids = []
    last_frame = None
    last_tracks = []
    for offset in range(30):
        ok, frame = cap.read()
        assert ok and frame is not None
        if offset % 3 != 0:
            continue
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        all_frame_ids.append({t.track_id for t in tracks})
        last_frame = frame
        last_tracks = tracks

    cap.release()

    assert all(len(ids) >= 4 for ids in all_frame_ids)
    common_ids = all_frame_ids[0].intersection(all_frame_ids[-1])
    assert len(common_ids) >= 4

    annotated = draw_tracks(last_frame, last_tracks)
    assert annotated.shape == last_frame.shape
