from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import PERSON_CLASS_ID, PersonDetector, draw_detections
from utils.helpers import load_config


def test_detector_handles_blank_frame():
    """Verify blank frame produces zero detections without errors."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)

    blank = np.zeros((404, 720, 3), dtype=np.uint8)
    result = detector.detect(blank)

    assert len(result) == 0
    assert result.boxes_xyxy.shape == (0, 4)
    assert result.confidences.shape == (0,)
    assert result.class_ids.shape == (0,)


def test_detector_detects_people_on_crowded_frame():
    """Verify PersonDetector finds multiple people with valid boxes on frame 1960."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1960)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    height, width = frame.shape[:2]
    result = detector.detect(frame)

    assert len(result) >= 4
    assert np.all(result.class_ids == PERSON_CLASS_ID)
    assert np.all(result.confidences >= cfg["detection"]["confidence_threshold"])

    for x1, y1, x2, y2 in result.boxes_xyxy:
        assert 0.0 <= x1 < x2 <= float(width)
        assert 0.0 <= y1 < y2 <= float(height)

    annotated = draw_detections(frame, result)
    assert annotated.shape == frame.shape


def test_detector_empty_aisle_frame_has_no_false_positives():
    """Verify empty aisle frame (frame 0) returns zero person detections."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    detector = PersonDetector.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    result = detector.detect(frame)
    assert len(result) == 0
