from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BehaviorAnalyzer, compute_iou, draw_poses, match_poses_to_tracks
from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson
from utils.helpers import load_config


def test_compute_iou_edge_cases():
    """Verify IoU returns 1.0 for identical boxes and 0.0 for disjoint boxes."""
    assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == 1.0
    assert compute_iou((0, 0, 50, 50), (100, 100, 150, 150)) == 0.0
    assert round(compute_iou((0, 0, 100, 100), (50, 0, 150, 100)), 4) == round(5000 / 15000, 4)


def test_match_poses_to_tracks_assigns_highest_iou_uniquely():
    """Verify 1-to-1 greedy IoU matching attaches pose keypoints to the right Track ID."""
    tracks = [
        TrackedPerson(1, (10.0, 20.0, 110.0, 220.0), 0.9, (60, 120), (60, 220)),
        TrackedPerson(2, (300.0, 30.0, 400.0, 230.0), 0.85, (350, 130), (350, 230)),
    ]
    pose_boxes = np.array(
        [
            [295.0, 28.0, 398.0, 228.0],  # Matches Track 2
            [12.0, 22.0, 112.0, 218.0],   # Matches Track 1
        ],
        dtype=np.float32,
    )
    kpts = np.zeros((2, 17, 3), dtype=np.float32)
    kpts[0, :, 0] = 350.0
    kpts[1, :, 0] = 60.0

    matched = match_poses_to_tracks(tracks, pose_boxes, kpts)
    assert set(matched.keys()) == {1, 2}
    assert matched[1][0, 0] == 60.0
    assert matched[2][0, 0] == 350.0


def test_pose_estimation_skips_empty_tracks_safely():
    """Verify estimate_poses returns empty dict immediately when no tracks are active."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    analyzer = BehaviorAnalyzer.from_config(cfg)
    blank = np.zeros((404, 720, 3), dtype=np.uint8)
    assert analyzer.estimate_poses(blank, tracks=[]) == {}


def test_pose_estimation_on_crowded_frame_1960():
    """Verify YOLOv8n-Pose extracts (17, 3) keypoints and matches tracked people on frame 1960."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    analyzer = BehaviorAnalyzer.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1960)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
    tracks = tracker.update(det, frame=frame)
    poses = analyzer.estimate_poses(frame, tracks)

    assert len(tracks) >= 4
    assert len(poses) >= 4
    for tid, kpts in poses.items():
        assert tid in {t.track_id for t in tracks}
        assert kpts.shape == (17, 3)

    rendered = draw_poses(frame, poses)
    assert rendered.shape == frame.shape
