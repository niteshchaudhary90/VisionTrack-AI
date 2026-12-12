"""Shared utility helpers for configuration, video inspection, timing, and formatting."""

from collections import deque
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML pipeline configuration from disk."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML structure in: {path}")
    return config


def format_timestamp(seconds: float) -> str:
    """Format elapsed video seconds as HH:MM:SS.xx (e.g., 00:01:14.50)."""
    safe_seconds = max(0.0, float(seconds))
    total_centiseconds = int(round(safe_seconds * 100))
    hours, remainder = divmod(total_centiseconds, 3600 * 100)
    minutes, remainder = divmod(remainder, 60 * 100)
    secs, centis = divmod(remainder, 100)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def resize_frame(frame: np.ndarray, target_width: int | None) -> np.ndarray:
    """Resize a BGR frame to target_width while preserving aspect ratio."""
    if target_width is None or target_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    scale = target_width / float(width)
    target_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_width, target_height), interpolation=interpolation)


def _decode_fourcc(fourcc_value: float) -> str:
    """Convert OpenCV numeric FOURCC code into a readable 4-character string."""
    code = int(fourcc_value)
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(ch if 32 <= ord(ch) <= 126 else "?" for ch in chars)


def inspect_video(video_path: str | Path) -> dict[str, Any]:
    """Open a video with OpenCV and return metadata plus suitability checks."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        codec = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        first_frame_ok, first_frame = cap.read()
        actual_shape = tuple(first_frame.shape) if first_frame_ok and first_frame is not None else None
    finally:
        cap.release()

    duration_sec = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0
    suitability = {
        "is_readable": bool(first_frame_ok),
        "has_valid_fps": fps > 0.0,
        "has_good_resolution": width >= 640 and height >= 360,
        "meets_30s_demo_length": duration_sec >= 30.0,
    }
    suitability["overall_ready"] = all(suitability.values())

    return {
        "path": str(path),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
        "codec": codec,
        "first_frame_ok": bool(first_frame_ok),
        "first_frame_shape": actual_shape,
        "suitability": suitability,
    }


class FPSMeter:
    """Rolling-window FPS meter for measuring real-time pipeline throughput."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))

    def tick(self) -> float:
        """Record a processed frame timestamp and return smoothed FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    video_file = cfg["video"]["input_path"]
    info = inspect_video(video_file)
    print("=== Video Inspection Report ===")
    for key, value in info.items():
        print(f"{key}: {value}")
