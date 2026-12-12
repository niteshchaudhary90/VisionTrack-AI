from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import format_timestamp, inspect_video, load_config, resize_frame


def test_input_video_inspection_passes_suitability():
    """Verify configured input video opens in OpenCV and meets tracking suitability criteria."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    video_path = PROJECT_ROOT / cfg["video"]["input_path"]
    info = inspect_video(video_path)

    assert info["first_frame_ok"] is True
    assert info["fps"] > 0
    assert info["width"] >= 640
    assert info["height"] >= 360
    assert info["frame_count"] > 0
    assert info["duration_sec"] >= 30.0
    assert info["suitability"]["overall_ready"] is True


def test_resize_frame_preserves_aspect_ratio():
    """Verify resize_frame maintains original aspect ratio when target_width is set."""
    dummy = np.zeros((400, 800, 3), dtype=np.uint8)
    resized = resize_frame(dummy, target_width=400)
    assert resized.shape == (200, 400, 3)

    unchanged = resize_frame(dummy, target_width=None)
    assert unchanged.shape == (400, 800, 3)


def test_format_timestamp_matches_company_example():
    """Verify timestamp formatting matches HH:MM:SS.xx format (e.g., 00:01:14.50)."""
    assert format_timestamp(74.5) == "00:01:14.50"
    assert format_timestamp(0.0) == "00:00:00.00"
