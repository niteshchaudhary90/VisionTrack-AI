"""Pipeline performance benchmarking script measuring per-stage latency, FPS, and RAM."""

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BehaviorAnalyzer
from detection import PersonDetector
from event_logger import EventLogger
from main import render_annotated_frame
from tracking import PersonTracker
from utils.helpers import FPSMeter, load_config, resize_frame
from zone_analytics import ZoneAnalytics


def benchmark_pipeline_stages(
    config_path: str | Path = "config.yaml",
    start_sec: float = 35.0,
    num_frames: int = 40,
    det_imgsz: int | None = None,
    pose_imgsz: int | None = None,
    pose_interval: int | None = None,
    frame_skip: int = 4,
) -> dict[str, Any]:
    """Measure per-module latency (ms), throughput (FPS), and process RAM on real frames."""
    cfg = load_config(config_path)
    if det_imgsz is not None:
        cfg["detection"]["imgsz"] = int(det_imgsz)
    if pose_imgsz is not None:
        cfg["behavior"]["pose_imgsz"] = int(pose_imgsz)
    if pose_interval is not None:
        cfg["behavior"]["pose_interval"] = int(pose_interval)

    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    zone_analytics = ZoneAnalytics.from_config(cfg)
    behavior = BehaviorAnalyzer.from_config(cfg)
    event_logger = EventLogger.from_config(cfg)
    fps_meter = FPSMeter(window_size=20)

    cap = cv2.VideoCapture(str(cfg["video"]["input_path"]))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg['video']['input_path']}")

    input_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    start_frame = int(round(start_sec * input_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    resize_width = cfg["video"].get("resize_width")

    # Collect sample frames first, then warm up models once before timing
    frames: list[tuple[float, Any]] = []
    idx = start_frame
    while len(frames) < num_frames:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        if (idx - start_frame) % frame_skip == 0:
            frames.append(((idx - start_frame) / input_fps, resize_frame(raw, resize_width)))
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError("No frames decoded for benchmarking.")

    # Warm-up pass to exclude one-time PyTorch/YOLO initialization overhead
    _warm_det = detector.detect(frames[0][1], conf_threshold=tracker.track_low_thresh)
    _warm_trk = tracker.update(_warm_det, frame=frames[0][1])
    _ = behavior.estimate_poses(frames[0][1], _warm_trk)
    tracker = PersonTracker.from_config(cfg)
    behavior._frame_counter = 0
    behavior._cached_poses.clear()

    stage_totals = {
        "detection_ms": 0.0,
        "tracking_ms": 0.0,
        "zone_analytics_ms": 0.0,
        "pose_behavior_ms": 0.0,
        "logging_render_ms": 0.0,
    }
    people_counts: list[int] = []
    process = psutil.Process(os.getpid())
    peak_rss_mb = process.memory_info().rss / (1024 * 1024)

    bench_start = time.perf_counter()
    for video_t, frame in frames:
        t0 = time.perf_counter()
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        t1 = time.perf_counter()
        tracks = tracker.update(det, frame=frame)
        t2 = time.perf_counter()
        zone_state = zone_analytics.update(tracks, timestamp_sec=video_t)
        t3 = time.perf_counter()
        poses, states = behavior.update(
            frame,
            tracks,
            timestamp_sec=video_t,
            active_dwell=zone_state["active_dwell"],
        )
        t4 = time.perf_counter()
        event_logger.update(tracks, zone_state, states, timestamp_sec=video_t)
        live_fps = fps_meter.tick()
        _ = render_annotated_frame(
            frame=frame,
            tracks=tracks,
            zone_analytics=zone_analytics,
            zone_state=zone_state,
            poses=poses,
            behaviors=states,
            current_fps=live_fps,
            video_time_sec=video_t,
            keypoint_min_conf=behavior.keypoint_min_conf,
        )
        t5 = time.perf_counter()

        stage_totals["detection_ms"] += (t1 - t0) * 1000.0
        stage_totals["tracking_ms"] += (t2 - t1) * 1000.0
        stage_totals["zone_analytics_ms"] += (t3 - t2) * 1000.0
        stage_totals["pose_behavior_ms"] += (t4 - t3) * 1000.0
        stage_totals["logging_render_ms"] += (t5 - t4) * 1000.0
        people_counts.append(len(tracks))

        rss_mb = process.memory_info().rss / (1024 * 1024)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb

    total_wall_sec = max(1e-6, time.perf_counter() - bench_start)
    n = len(frames)
    avg_stages = {k: round(v / n, 2) for k, v in stage_totals.items()}
    total_ms_per_frame = round(sum(avg_stages.values()), 2)

    return {
        "config": {
            "det_imgsz": cfg["detection"]["imgsz"],
            "pose_imgsz": cfg["behavior"]["pose_imgsz"],
            "pose_interval": cfg["behavior"]["pose_interval"],
            "device": cfg["detection"]["device"],
            "frame_skip": frame_skip,
        },
        "frames_benchmarked": n,
        "avg_people_per_frame": round(sum(people_counts) / n, 2),
        "avg_stage_latency_ms": avg_stages,
        "total_latency_ms_per_frame": total_ms_per_frame,
        "measured_pipeline_fps": round(n / total_wall_sec, 2),
        "peak_rss_memory_mb": round(peak_rss_mb, 1),
    }


if __name__ == "__main__":
    experiments = [
        ("Config A (Default: det=640, pose=480, interval=1)", 640, 480, 1),
        ("Config B (Pose Stride: det=640, pose=480, interval=2)", 640, 480, 2),
        ("Config C (Fast CPU: det=480, pose=480, interval=2)", 480, 480, 2),
    ]

    all_results: list[dict[str, Any]] = []
    for label, d_sz, p_sz, p_int in experiments:
        res = benchmark_pipeline_stages(
            config_path="config.yaml",
            start_sec=35.0,
            num_frames=30,
            det_imgsz=d_sz,
            pose_imgsz=p_sz,
            pose_interval=p_int,
            frame_skip=4,
        )
        res["label"] = label
        all_results.append(res)
        print(f"\n=== {label} ===")
        print(f"  Measured FPS: {res['measured_pipeline_fps']} FPS ({res['total_latency_ms_per_frame']} ms/frame)")
        print(f"  Avg People/Frame: {res['avg_people_per_frame']}")
        print(f"  Stage Breakdown (ms): {res['avg_stage_latency_ms']}")
        print(f"  Peak RSS Memory: {res['peak_rss_memory_mb']} MB")

    out_path = Path("output/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved benchmark report to: {out_path}")
