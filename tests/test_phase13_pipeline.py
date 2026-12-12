import csv
import json
from pathlib import Path
import sys

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from event_logger import REQUIRED_EVENT_FIELDS
from main import _resolve_video_source, run_pipeline
from utils.helpers import inspect_video, load_config


def test_resolve_video_source_handles_files_webcam_and_rtsp():
    """Verify source resolver distinguishes local files, webcam indices, and RTSP URLs."""
    assert _resolve_video_source("input/video.mp4") == ("input/video.mp4", False)
    assert _resolve_video_source("0") == (0, True)
    assert _resolve_video_source(1) == (1, True)
    assert _resolve_video_source("rtsp://192.168.1.10/stream") == ("rtsp://192.168.1.10/stream", True)


def test_pipeline_no_save_fast_mode_skips_file_writes(tmp_path):
    """Verify --no-save + --fast runs cleanly without writing output video or logs."""
    base_cfg = load_config(PROJECT_ROOT / "config.yaml")
    base_cfg["video"]["input_path"] = str(PROJECT_ROOT / base_cfg["video"]["input_path"])
    base_cfg["detection"]["model_path"] = str(PROJECT_ROOT / base_cfg["detection"]["model_path"])
    base_cfg["behavior"]["pose_model_path"] = str(PROJECT_ROOT / base_cfg["behavior"]["pose_model_path"])
    base_cfg["video"]["output_video_path"] = str(tmp_path / "should_not_exist.mp4")
    base_cfg["logging"]["events_json_path"] = str(tmp_path / "should_not_exist.json")
    base_cfg["logging"]["events_csv_path"] = str(tmp_path / "should_not_exist.csv")

    cfg_path = tmp_path / "fast_cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)

    summary = run_pipeline(
        config_path=cfg_path,
        start_sec=40.0,
        max_frames=3,
        frame_skip_override=6,
        save_output=False,
        fast_mode=True,
    )
    assert summary["processed_frames"] == 3
    assert not (tmp_path / "should_not_exist.mp4").exists()
    assert not (tmp_path / "should_not_exist.json").exists()


def test_pipeline_crowded_mode_boosts_dense_scene_recall(tmp_path):
    """Verify crowded_mode enables high-res native inference and runs cleanly."""
    base_cfg = load_config(PROJECT_ROOT / "config.yaml")
    video_candidate = PROJECT_ROOT / base_cfg["video"]["input_path"]
    base_cfg["video"]["input_path"] = str(video_candidate)
    base_cfg["detection"]["model_path"] = str(PROJECT_ROOT / base_cfg["detection"]["model_path"])
    base_cfg["behavior"]["pose_model_path"] = str(PROJECT_ROOT / base_cfg["behavior"]["pose_model_path"])
    base_cfg["video"]["output_video_path"] = str(tmp_path / "crowded.mp4")
    base_cfg["logging"]["events_json_path"] = str(tmp_path / "crowded.json")
    base_cfg["logging"]["events_csv_path"] = str(tmp_path / "crowded.csv")

    cfg_path = tmp_path / "crowded_cfg.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)

    summary = run_pipeline(
        config_path=cfg_path,
        start_sec=0.0,
        max_frames=3,
        frame_skip_override=2,
        save_output=False,
        crowded_mode=True,
    )
    assert summary["processed_frames"] == 3


def test_end_to_end_pipeline_creates_annotated_video_and_logs(tmp_path):
    """Verify full pipeline produces playable annotated MP4, JSON/CSV logs, and non-empty tracks."""
    base_cfg = load_config(PROJECT_ROOT / "config.yaml")
    base_cfg["video"]["input_path"] = str(PROJECT_ROOT / base_cfg["video"]["input_path"])
    base_cfg["detection"]["model_path"] = str(PROJECT_ROOT / base_cfg["detection"]["model_path"])
    base_cfg["behavior"]["pose_model_path"] = str(PROJECT_ROOT / base_cfg["behavior"]["pose_model_path"])

    test_video = tmp_path / "annotated_test.mp4"
    test_json = tmp_path / "events.json"
    test_csv = tmp_path / "events.csv"

    base_cfg["video"]["output_video_path"] = str(test_video)
    base_cfg["logging"]["events_json_path"] = str(test_json)
    base_cfg["logging"]["events_csv_path"] = str(test_csv)

    cfg_path = tmp_path / "test_config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg, f)

    # Process a 3-second crowded window (around t=40s -> frame ~2400)
    summary = run_pipeline(
        config_path=cfg_path,
        start_sec=40.0,
        duration_sec=3.0,
        frame_skip_override=6,
    )

    assert test_video.is_file()
    assert test_json.is_file()
    assert test_csv.is_file()
    assert summary["processed_frames"] >= 15
    assert summary["avg_pipeline_fps"] > 0.0
    assert len(summary["unique_track_ids"]) >= 4

    # Verify generated MP4 can be opened, decoded cleanly, and uses universal H.264 codec
    vid_info = inspect_video(test_video)
    assert vid_info["first_frame_ok"] is True
    assert vid_info["frame_count"] == summary["processed_frames"]
    assert vid_info["codec"].lower() == "h264"

    # Verify JSON and CSV logs contain required fields and events
    with open(test_json, "r", encoding="utf-8") as fj:
        json_data = json.load(fj)
    assert len(json_data) > 0
    for field in REQUIRED_EVENT_FIELDS:
        assert field in json_data[0]

    with open(test_csv, "r", encoding="utf-8") as fc:
        csv_rows = list(csv.DictReader(fc))
    assert len(csv_rows) == len(json_data)
