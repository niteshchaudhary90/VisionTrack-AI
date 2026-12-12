from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark import benchmark_pipeline_stages
from utils.helpers import FPSMeter


def test_fps_meter_measures_realistic_frame_rate():
    """Verify FPSMeter accurately computes smoothed FPS over timed frames."""
    meter = FPSMeter(window_size=5)
    assert meter.tick() == 0.0  # First tick has no elapsed interval yet

    for _ in range(4):
        time.sleep(0.05)  # ~20 FPS
        fps = meter.tick()

    assert 10.0 <= fps <= 25.0


def test_benchmark_pipeline_reports_stage_latencies_and_memory():
    """Verify benchmark utility runs cleanly and measures positive FPS, stage ms, and RAM."""
    report = benchmark_pipeline_stages(
        config_path=PROJECT_ROOT / "config.yaml",
        start_sec=38.0,
        num_frames=5,
        det_imgsz=640,
        pose_imgsz=480,
        pose_interval=1,
        frame_skip=4,
    )
    assert report["frames_benchmarked"] == 5
    assert report["measured_pipeline_fps"] > 0.0
    assert report["total_latency_ms_per_frame"] > 0.0
    assert report["peak_rss_memory_mb"] > 50.0
    for key in (
        "detection_ms",
        "tracking_ms",
        "zone_analytics_ms",
        "pose_behavior_ms",
        "logging_render_ms",
    ):
        assert report["avg_stage_latency_ms"][key] >= 0.0
