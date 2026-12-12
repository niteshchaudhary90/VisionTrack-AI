"""End-to-end Computer Vision & Behavior Analytics pipeline entrypoint."""

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

PREVIEW_WINDOW_NAME = "VisionTrack AI - Live Behavior Analytics (Press Q to quit)"

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BEHAVIOR_COLORS, BehaviorAnalyzer, BehaviorState, draw_poses
from detection import PersonDetector
from event_logger import EventLogger
from tracking import PersonTracker, TrackedPerson, _track_color
from utils.helpers import FPSMeter, format_timestamp, load_config, resize_frame
from zone_analytics import ZoneAnalytics, draw_trajectories


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int] = (20, 20, 20),
    text_color: tuple[int, int, int] = (255, 255, 255),
    border_color: tuple[int, int, int] | None = None,
    font_scale: float = 0.45,
) -> None:
    """Draw readable text inside a compact filled box clamped inside frame bounds."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 5, 4

    x = max(2, min(int(origin[0]), max(2, w - tw - 2 * pad_x - 2)))
    y_bottom = max(th + 2 * pad_y + 2, min(int(origin[1]), h - 2))
    y_top = y_bottom - th - 2 * pad_y
    x_right = min(w - 1, x + tw + 2 * pad_x)

    cv2.rectangle(frame, (x, y_top), (x_right, y_bottom), bg_color, -1)
    if border_color is not None:
        cv2.rectangle(frame, (x, y_top), (x_right, y_bottom), border_color, 1)
    cv2.putText(
        frame,
        text,
        (x + pad_x, y_bottom - pad_y - baseline // 2 + 1),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_annotated_frame(
    frame: np.ndarray,
    tracks: list[TrackedPerson],
    zone_analytics: ZoneAnalytics,
    zone_state: dict[str, Any],
    poses: dict[int, np.ndarray],
    behaviors: dict[int, BehaviorState],
    current_fps: float,
    video_time_sec: float,
    keypoint_min_conf: float = 0.35,
) -> np.ndarray:
    """Render all 7 required visual analytics layers onto a frame."""
    # 1. Translucent polygon zones & boundaries
    annotated = zone_analytics.draw_zones(frame, alpha=0.18, zone_counts=None)

    # 2. Smooth trajectory trails for active individuals
    annotated = draw_trajectories(annotated, tracks, zone_state.get("trajectories", {}))

    # 3. Pose skeletons
    annotated = draw_poses(annotated, poses, min_conf=keypoint_min_conf)

    # 4. Bounding boxes, persistent Track IDs, real-time behaviors, and dwell timers
    active_dwell = zone_state.get("active_dwell", {})
    for track in tracks:
        tid = track.track_id
        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox]
        state = behaviors.get(tid)
        box_color = (0, 0, 255) if (state and state.is_loitering) else _track_color(tid)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(annotated, track.center, 4, box_color, -1)

        action_text = state.action if state is not None else "Tracked"
        if state is not None and state.is_loitering and state.action != "Loitering":
            action_text = f"{state.action} [LOITER]"

        pill_bg = (0, 0, 160) if (state and state.is_loitering) else (20, 20, 20)
        action_color = BEHAVIOR_COLORS.get(state.action, (255, 255, 255)) if state else (255, 255, 255)
        if state and state.is_loitering:
            action_color = (255, 255, 255)

        _draw_label_pill(
            annotated,
            f"ID #{tid} | {action_text}",
            origin=(x1, max(52, y1 - 4)),
            bg_color=pill_bg,
            text_color=action_color,
            border_color=box_color,
            font_scale=0.44,
        )

        dwell_map = active_dwell.get(tid, {})
        if dwell_map:
            max_dwell = max(dwell_map.values())
            _draw_label_pill(
                annotated,
                f"Dwell: {max_dwell:.1f}s",
                origin=(x1, min(annotated.shape[0] - 4, y2 + 18)),
                bg_color=(25, 25, 25),
                text_color=(255, 255, 255),
                border_color=box_color,
                font_scale=0.42,
            )

    # 5. Top HUD strip: Live FPS, video timestamp, tracked count, and zone occupancy
    h, w = annotated.shape[:2]
    hud_overlay = annotated.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, 30), (15, 15, 15), -1)
    cv2.addWeighted(hud_overlay, 0.72, annotated, 0.28, 0.0, dst=annotated)

    zone_counts = zone_state.get("zone_counts", {})
    zone_summary = " | ".join(
        f"{name.split(' - ')[0]}: {cnt}" for name, cnt in zone_counts.items()
    )
    hud_text = (
        f"FPS: {current_fps:.1f}  |  Time: {format_timestamp(video_time_sec)}  |  "
        f"Active: {len(tracks)}  |  {zone_summary}"
    )
    cv2.putText(
        annotated,
        hud_text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 180),
        1,
        cv2.LINE_AA,
    )
    return annotated


def _transcode_to_h264(video_path: Path) -> bool:
    """Re-encode OpenCV mp4v output to browser/Windows-compatible H.264 (avc1/yuv420p)."""
    if not video_path.is_file():
        return False
    try:
        import imageio_ffmpeg
    except ImportError:
        return False

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    temp_out = video_path.with_name(f"{video_path.stem}_h264{video_path.suffix}")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(temp_out),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode == 0 and temp_out.is_file() and temp_out.stat().st_size > 0:
        temp_out.replace(video_path)
        return True
    if temp_out.exists():
        temp_out.unlink()
    return False


def _get_work_area() -> tuple[int, int, int, int]:
    """Return usable desktop work area (left, top, right, bottom) in logical pixels."""
    if sys.platform == "win32":
        try:
            rect = wintypes.RECT()
            # SPI_GETWORKAREA = 0x0030 excludes taskbar in OpenCV's DPI-unaware coordinate space.
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 0 and h > 0:
                    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        except Exception:
            pass
    return 0, 0, 1280, 720


def compute_fitted_preview_geometry(
    frame_w: int,
    frame_h: int,
    work_area: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Scale preview window proportionally so titlebar and borders never overflow the screen."""
    left, top, right, bottom = work_area or _get_work_area()
    work_w = max(320, right - left)
    work_h = max(240, bottom - top)

    # Reserve room for Windows titlebar, window borders, and comfortable visual margins.
    max_w = max(320, int((work_w - 60) * 0.90))
    max_h = max(240, int((work_h - 80) * 0.92))

    scale = min(1.0, max_w / max(1, float(frame_w)), max_h / max(1, float(frame_h)))
    disp_w = max(1, int(round(frame_w * scale)))
    disp_h = max(1, int(round(frame_h * scale)))

    pos_x = left + max(12, (work_w - disp_w) // 2)
    pos_y = top + max(12, (work_h - disp_h - 40) // 2)
    return disp_w, disp_h, pos_x, pos_y


def _show_fitted_preview(
    window_name: str,
    frame: np.ndarray,
    window_initialized: bool,
    wait_ms: int = 1,
) -> tuple[bool, int]:
    """Display frame inside a resizable preview window fitted cleanly within desktop bounds."""
    if not window_initialized:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    cv2.imshow(window_name, frame)

    if not window_initialized:
        fh, fw = frame.shape[:2]
        disp_w, disp_h, pos_x, pos_y = compute_fitted_preview_geometry(fw, fh)
        cv2.resizeWindow(window_name, disp_w, disp_h)
        cv2.moveWindow(window_name, pos_x, pos_y)

    key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
    return True, key


def _resolve_video_source(source: str | int) -> tuple[str | int, bool]:
    """Parse video source path, webcam index ('0'), or RTSP/HTTP live stream URL."""
    if isinstance(source, int):
        return source, True
    text = str(source).strip()
    if text.isdigit():
        return int(text), True
    is_stream = text.lower().startswith(("rtsp://", "http://", "https://"))
    return text, is_stream


def run_pipeline(
    config_path: str | Path = "config.yaml",
    source_override: str | int | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    max_frames: int | None = None,
    frame_skip_override: int | None = None,
    output_video_override: str | Path | None = None,
    show_preview: bool = False,
    save_output: bool = True,
    fast_mode: bool = False,
    crowded_mode: bool = False,
    realtime_mode: bool | None = None,
) -> dict[str, Any]:
    """Execute the detection, tracking, zone analytics, behavior, logging, and video pipeline."""
    cfg = load_config(config_path)
    video_cfg = cfg.get("video", {})

    if crowded_mode:
        video_cfg["resize_width"] = None
        cfg.setdefault("detection", {})["imgsz"] = 960
        cfg.setdefault("tracking", {})["track_high_thresh"] = 0.28
        cfg.setdefault("tracking", {})["new_track_thresh"] = 0.30
        cfg.setdefault("tracking", {})["track_low_thresh"] = 0.12
        cfg.setdefault("behavior", {})["pose_imgsz"] = 640
        cfg.setdefault("behavior", {})["pose_interval"] = 2
    elif fast_mode:
        cfg.setdefault("detection", {})["imgsz"] = 480
        cfg.setdefault("behavior", {})["pose_imgsz"] = 480
        cfg.setdefault("behavior", {})["pose_interval"] = 2

    raw_source = source_override if source_override is not None else video_cfg["input_path"]
    resolved_source, is_live_stream = _resolve_video_source(raw_source)

    output_video_path = Path(output_video_override or video_cfg["output_video_path"])
    if save_output:
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

    resize_width = video_cfg.get("resize_width")
    if is_live_stream and resize_width is None:
        resize_width = 720  # Keep live webcam/RTSP frames responsive on CPU

    cfg_max_frames = max_frames if max_frames is not None else video_cfg.get("max_frames")

    cap = cv2.VideoCapture(resolved_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {resolved_source}")

    input_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if input_fps <= 0.0 or input_fps > 120.0:
        input_fps = 15.0 if is_live_stream else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_skip_override is not None:
        frame_skip = max(1, int(frame_skip_override))
    elif is_live_stream:
        frame_skip = 1
    else:
        cfg_skip = max(1, int(video_cfg.get("frame_skip", 1)))
        frame_skip = max(1, min(cfg_skip, max(1, int(round(input_fps / 15.0)))))

    if is_live_stream:
        start_frame = 0
        end_frame = None
    else:
        start_frame = max(0, int(round(start_sec * input_fps)))
        if total_frames > 0 and start_frame >= total_frames:
            cap.release()
            raise ValueError(
                f"start_sec ({start_sec}s) exceeds video duration ({total_frames / input_fps:.1f}s)."
            )
        if duration_sec is not None and duration_sec > 0:
            end_frame = min(total_frames, start_frame + int(round(duration_sec * input_fps)))
        else:
            end_frame = total_frames
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    zone_analytics = ZoneAnalytics.from_config(cfg)
    behavior = BehaviorAnalyzer.from_config(cfg)
    event_logger = EventLogger.from_config(cfg)
    fps_meter = FPSMeter(window_size=20)

    writer: cv2.VideoWriter | None = None
    output_fps = input_fps / float(frame_skip)

    # Keep saved MP4 output deterministic; default to 1.0x real-time sync during live --show --no-save previews.
    use_realtime_sync = (
        not is_live_stream
        and not save_output
        and (show_preview if realtime_mode is None else bool(realtime_mode))
    )

    processed_frames = 0
    fps_samples: list[float] = []
    last_video_t = 0.0
    preview_frame_saved = False
    zones_scaled = False
    preview_window_ready = False
    playback_start: float | None = None
    wall_start = time.perf_counter()
    raw_idx = start_frame

    try:
        while True:
            if use_realtime_sync and playback_start is not None:
                elapsed_wall = time.perf_counter() - playback_start
                target_raw_idx = start_frame + int(round(elapsed_wall * input_fps))
                if end_frame is not None:
                    target_raw_idx = min(target_raw_idx, end_frame)
                while raw_idx < target_raw_idx:
                    if not cap.grab():
                        break
                    raw_idx += 1

            if end_frame is not None and raw_idx >= end_frame:
                break
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                break

            curr_idx = raw_idx
            raw_idx += 1
            if not use_realtime_sync and (curr_idx - start_frame) % frame_skip != 0:
                continue
            if cfg_max_frames is not None and processed_frames >= int(cfg_max_frames):
                break

            frame = resize_frame(raw_frame, resize_width)
            fh, fw = frame.shape[:2]
            if not zones_scaled:
                zone_analytics.scale_to_frame(fw, fh)
                zones_scaled = True
            if save_output and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_video_path), fourcc, output_fps, (fw, fh))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not initialize VideoWriter at: {output_video_path}")

            if is_live_stream:
                video_t = time.perf_counter() - wall_start
                if duration_sec is not None and duration_sec > 0 and video_t > duration_sec:
                    break
            else:
                video_t = (curr_idx - start_frame) / input_fps
            last_video_t = video_t

            detections = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
            tracks = tracker.update(detections, frame=frame)
            zone_state = zone_analytics.update(tracks, timestamp_sec=video_t)
            poses, behaviors = behavior.update(
                frame,
                tracks,
                timestamp_sec=video_t,
                active_dwell=zone_state["active_dwell"],
            )
            event_logger.update(tracks, zone_state, behaviors, timestamp_sec=video_t)

            live_fps = fps_meter.tick()
            if live_fps > 0.0:
                fps_samples.append(live_fps)

            annotated = render_annotated_frame(
                frame=frame,
                tracks=tracks,
                zone_analytics=zone_analytics,
                zone_state=zone_state,
                poses=poses,
                behaviors=behaviors,
                current_fps=live_fps,
                video_time_sec=video_t,
                keypoint_min_conf=behavior.keypoint_min_conf,
            )
            if writer is not None:
                writer.write(annotated)
            processed_frames += 1
            if use_realtime_sync and playback_start is None:
                playback_start = time.perf_counter()

            if save_output and not preview_frame_saved and len(tracks) >= 4 and video_t >= 2.0:
                cv2.imwrite(str(output_video_path.parent / "phase13_overlay_preview.jpg"), annotated)
                preview_frame_saved = True

            if show_preview:
                wait_ms = 1
                if use_realtime_sync and playback_start is not None:
                    ahead_sec = video_t - (time.perf_counter() - playback_start)
                    if ahead_sec > 0.002:
                        wait_ms = min(500, max(1, int(round(ahead_sec * 1000.0))))
                preview_window_ready, key = _show_fitted_preview(
                    PREVIEW_WINDOW_NAME,
                    annotated,
                    preview_window_ready,
                    wait_ms=wait_ms,
                )
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_preview:
            cv2.destroyAllWindows()

    if save_output:
        _transcode_to_h264(output_video_path)

    closing_events = zone_analytics.finalize(last_video_t)
    event_logger.record_zone_events(closing_events)
    if save_output:
        json_path, csv_path = event_logger.export_all()
    else:
        json_path, csv_path = None, None

    total_wall_sec = max(1e-6, time.perf_counter() - wall_start)
    avg_fps = processed_frames / total_wall_sec

    return {
        "output_video_path": str(output_video_path) if save_output else "Not saved (--no-save)",
        "events_json_path": str(json_path) if json_path else "Not saved (--no-save)",
        "events_csv_path": str(csv_path) if csv_path else "Not saved (--no-save)",
        "processed_frames": processed_frames,
        "output_video_fps": round(output_fps, 2),
        "output_duration_sec": (
            round(last_video_t, 2)
            if (is_live_stream or use_realtime_sync)
            else (round(processed_frames / output_fps, 2) if output_fps > 0 else 0.0)
        ),
        "wall_time_sec": round(total_wall_sec, 2),
        "avg_pipeline_fps": round(avg_fps, 2),
        "unique_track_ids": sorted(tracker.seen_track_ids),
        "total_events": len(event_logger.events),
        "dwell_summary": zone_analytics.get_dwell_summary(),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line options for running the analytics pipeline."""
    parser = argparse.ArgumentParser(description="VisionTrack AI - Computer Vision & Behavior Analytics Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--source", default=None, help="Video path, webcam index (e.g. 0), or RTSP URL")
    parser.add_argument("--output-video", default=None, help="Optional custom output MP4 path")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in input video (seconds)")
    parser.add_argument("--duration-sec", type=float, default=None, help="Optional clip duration limit (seconds)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum processed frames limit")
    parser.add_argument("--frame-skip", type=int, default=None, help="Override frame_skip from config.yaml")
    parser.add_argument("--show", action="store_true", help="Display live preview window while processing")
    parser.add_argument("--no-save", action="store_true", help="Run live preview without overwriting output files")
    parser.add_argument("--fast", action="store_true", help="Use fast CPU profile (det=480, pose=480, interval=2)")
    parser.add_argument("--crowded", action="store_true", help="High-recall mode for dense wide-room CCTV (det=960, lower ByteTrack thresh)")
    parser.add_argument("--realtime", action="store_true", help="Force 1.0x real-time pacing during live --show --no-save preview")
    parser.add_argument("--no-realtime", action="store_true", help="Disable 1.0x pacing and step through every selected frame sequentially")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    is_live_arg = args.source is not None and _resolve_video_source(args.source)[1]
    realtime_opt = False if args.no_realtime else (True if args.realtime else None)
    summary = run_pipeline(
        config_path=args.config,
        source_override=args.source,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        max_frames=args.max_frames,
        frame_skip_override=args.frame_skip,
        output_video_override=args.output_video,
        show_preview=args.show or is_live_arg,
        save_output=not args.no_save,
        fast_mode=args.fast,
        crowded_mode=args.crowded,
        realtime_mode=realtime_opt,
    )
    print("=== Pipeline Execution Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
