# VisionTrack AI: Complete Code Guide

This guide explains the project from a beginner's perspective and then traces the exact execution flow through the code. It covers the full pipeline, the state held by each module, the data passed between modules, configuration, outputs, and common failure points.

> Source links in this guide are relative to this file.

## 1. What the program does

VisionTrack AI reads a video, webcam, or network stream and processes one frame at a time:

1. Detect people.
2. Assign persistent Track IDs.
3. Check which polygon zone each person's floor-point is inside.
4. Estimate pose keypoints and classify behavior.
5. Log zone and behavior events.
6. Draw all analytics onto the frame.
7. Save an annotated video and JSON/CSV event files.

The pipeline is deliberately modular. [`main.py`](../main.py) coordinates the modules, but the actual logic is divided among:

| Module | Responsibility |
|---|---|
| [`detection.py`](../detection.py) | Load YOLOv8n and return person-only boxes |
| [`tracking.py`](../tracking.py) | Assign persistent IDs with ByteTrack |
| [`zone_analytics.py`](../zone_analytics.py) | Polygon occupancy, entry/exit, dwell, and trails |
| [`behavior.py`](../behavior.py) | Pose estimation, speed, action, and loitering |
| [`event_logger.py`](../event_logger.py) | Rate-limited structured event collection/export |
| [`utils/helpers.py`](../utils/helpers.py) | YAML loading, resizing, timestamps, video inspection, FPS |
| [`main.py`](../main.py) | Orchestration, rendering, preview, video writing, CLI |
| [`utils/benchmark.py`](../utils/benchmark.py) | Stage latency, throughput, and memory benchmark |

## 2. System architecture

```mermaid
flowchart LR
    A["config.yaml"] --> B["main.py<br/>run_pipeline()"]
    C["Video / webcam / RTSP"] --> D["cv2.VideoCapture"]
    D --> E["Raw frame"]
    E --> F["resize_frame()"]
    F --> G["PersonDetector<br/>YOLOv8n"]
    G --> H["DetectionResult"]
    H --> I["PersonTracker<br/>ByteTrack"]
    I --> J["TrackedPerson list"]
    J --> K["ZoneAnalytics"]
    J --> L["BehaviorAnalyzer<br/>YOLOv8n-Pose"]
    K --> M["zone_state"]
    M --> L
    L --> N["poses + behaviors"]
    K --> O["EventLogger"]
    N --> O
    J --> P["render_annotated_frame()"]
    K --> P
    N --> P
    P --> Q["Annotated frame"]
    Q --> R["VideoWriter / preview"]
    O --> S["events.json / events.csv"]
```

The important design rule is that each stage returns plain Python objects or dictionaries. No stage directly calls the next stage. `run_pipeline()` is the coordinator that passes the previous output into the next stage.

## 3. Entry point and startup

The executable entry point is the `if __name__ == "__main__"` block at the end of [`main.py`](../main.py).

```mermaid
sequenceDiagram
    participant User
    participant CLI as parse_args()
    participant Main as run_pipeline()
    participant Config as load_config()
    participant Models as detector/tracker/zones/behavior/logger

    User->>CLI: python main.py [options]
    CLI-->>Main: argparse.Namespace
    Main->>Config: load_config(config_path)
    Config-->>Main: cfg dictionary
    Main->>Models: Create all modules from cfg
    Models-->>Main: Ready objects
    Main->>Main: Open source and begin frame loop
```

### Command-line options

`parse_args()` defines:

- `--config`: YAML file, default `config.yaml`
- `--source`: video path, webcam index such as `0`, or RTSP/HTTP URL
- `--output-video`: custom output MP4 path
- `--start-sec`: start offset for a file
- `--duration-sec`: maximum clip duration
- `--max-frames`: maximum processed frames
- `--frame-skip`: override configured frame skip
- `--show`: display the OpenCV preview
- `--no-save`: do not create output video or event exports
- `--fast`: lower detection and pose inference sizes
- `--crowded`: high-recall settings for dense footage
- `--realtime`: force real-time pacing for a file preview
- `--no-realtime`: process selected frames as fast as possible

When a live source is supplied, `show_preview` is automatically enabled. `_resolve_video_source()` converts a numeric string such as `"0"` into integer webcam index `0`; RTSP/HTTP strings are marked as live streams.

### Configuration loading

`load_config()` in [`utils/helpers.py`](../utils/helpers.py) reads YAML with `yaml.safe_load()`. It raises:

- `FileNotFoundError` if the file does not exist.
- `ValueError` if the YAML root is not a dictionary.

The returned dictionary has these top-level sections:

- `video`
- `detection`
- `tracking`
- `zones`
- `behavior`
- `logging`

The exact fields are documented in [`config.yaml`](../config.yaml).

## 4. `run_pipeline()` in detail

`run_pipeline()` is the main control function. Its execution can be grouped into setup, frame loop, cleanup, and summary.

```mermaid
flowchart TD
    A["Load config"] --> B["Apply fast/crowded overrides"]
    B --> C["Resolve source and output path"]
    C --> D["Open cv2.VideoCapture"]
    D --> E["Read FPS and frame count"]
    E --> F["Calculate frame skip/start/end"]
    F --> G["Create detector, tracker, zones, behavior, logger"]
    G --> H{"Frame loop"}
    H --> I["Read / skip / limit frame"]
    I --> J["Resize frame"]
    J --> K["Scale zones once"]
    K --> L["Detection"]
    L --> M["Tracking"]
    M --> N["Zone analytics"]
    N --> O["Pose + behavior"]
    O --> P["Event logging"]
    P --> Q["Render overlay"]
    Q --> R["Write preview / output"]
    R --> H
    H --> S["Release capture/writer"]
    S --> T["Finalize open zone visits"]
    T --> U["Export events"]
    U --> V["Return summary dictionary"]
```

### 4.1 Setup

1. `load_config(config_path)` loads YAML.
2. Fast/crowded profiles modify values in memory:
   - `fast_mode`: detection `480`, pose `480`, pose interval `2`.
   - `crowded_mode`: full-resolution frames, detection `960`, lower ByteTrack thresholds, pose `640`, pose interval `2`.
3. `_resolve_video_source()` decides whether the source is a webcam index or live stream.
4. `cv2.VideoCapture` opens the source.
5. Input FPS is read. Invalid or impossible FPS values fall back to `15` for live sources or `30` for files.
6. Frame skip is calculated:
   - live source: `1`
   - file: configured skip, capped to approximately `input_fps / 15`
7. Start and end frame positions are calculated for files.
8. All modules are created by their `from_config()` class methods.

### 4.2 The per-frame loop

The core loop in `run_pipeline()` is the most important part to understand.

```mermaid
sequenceDiagram
    participant Main
    participant Detector
    participant Tracker
    participant Zones
    participant Behavior
    participant Logger
    participant Renderer

    Main->>Main: read raw frame
    Main->>Main: resize and calculate video_t
    Main->>Detector: detect(frame, conf=track_low_thresh)
    Detector-->>Main: DetectionResult
    Main->>Tracker: update(detections, frame)
    Tracker-->>Main: list[TrackedPerson]
    Main->>Zones: update(tracks, video_t)
    Zones-->>Main: zone_state
    Main->>Behavior: update(frame, tracks, video_t, active_dwell)
    Behavior-->>Main: poses, behaviors
    Main->>Logger: update(tracks, zone_state, behaviors, video_t)
    Logger-->>Main: event records
    Main->>Renderer: render_annotated_frame(...)
    Renderer-->>Main: annotated frame
    Main->>Main: write frame / preview
```

The loop performs these actions:

1. For real-time file preview, it optionally grabs frames to catch up with wall-clock time.
2. It stops at `end_frame`, if present.
3. `cap.read()` decodes one raw frame.
4. It applies frame skipping using `(curr_idx - start_frame) % frame_skip`.
5. It applies `max_frames`, if configured.
6. `resize_frame()` changes width to `resize_width` while preserving aspect ratio.
7. `ZoneAnalytics.scale_to_frame()` scales configured polygon coordinates once.
8. A `cv2.VideoWriter` is initialized on the first frame.
9. `video_t` is calculated:
   - file: `(frame_index - start_frame) / input_fps`
   - live: elapsed wall time since pipeline start
10. Detection, tracking, zones, behavior, logging, and rendering run in order.
11. The annotated frame is written or shown.

### 4.3 Cleanup and summary

The `finally` block always releases the capture, releases the writer, and closes preview windows. After the loop:

1. `_transcode_to_h264()` replaces the OpenCV `mp4v` file with a browser-compatible H.264 file.
2. `zone_analytics.finalize()` closes visits that are still open.
3. Closing zone events are added to `EventLogger`.
4. JSON and CSV files are exported unless `save_output=False`.
5. `run_pipeline()` returns a summary dictionary containing paths, frame count, FPS, duration, IDs, event count, and dwell summary.

## 5. Stage-by-stage code explanation

### 5.1 Detection: [`detection.py`](../detection.py)

`PersonDetector` wraps Ultralytics `YOLO`.

```mermaid
flowchart LR
    A["BGR NumPy frame"] --> B["YOLO.predict()"]
    B --> C["COCO class 0 only"]
    C --> D["boxes.xyxy"]
    C --> E["boxes.conf"]
    C --> F["boxes.cls"]
    D --> G["DetectionResult"]
    E --> G
    F --> G
```

`DetectionResult` contains:

- `boxes_xyxy`: `N x 4` float array
- `confidences`: `N` float array
- `class_ids`: `N` integer array
- `raw_boxes`: original Ultralytics boxes object

The pipeline passes `tracker.track_low_thresh` to `detect()`. This is intentional: the detector uses a low confidence threshold so ByteTrack can use low-score candidates for occlusion recovery. The YOLO `classes=[0]` filter means only COCO person detections are accepted.

`draw_detections()` is a standalone visualization helper used by module demos.

### 5.2 Tracking: [`tracking.py`](../tracking.py)

`PersonTracker` creates a Ultralytics `BYTETracker`.

The tracker expects a boxes object with `xyxy`, `conf`, `cls`, and `xywh`. `SimpleBoxes` adapts `DetectionResult` arrays into that interface.

```mermaid
flowchart LR
    A["DetectionResult"] --> B["SimpleBoxes"]
    B --> C["BYTETracker.update()"]
    C --> D["TrackedPerson rows"]
    D --> E["track_id"]
    D --> F["bbox"]
    D --> G["center"]
    D --> H["foot_point"]
```

Each `TrackedPerson` stores:

- `track_id`: persistent ID assigned by ByteTrack
- `bbox`: `(x1, y1, x2, y2)`
- `confidence`: tracking score
- `center`: bounding-box center
- `foot_point`: `(center_x, bottom_y)`
- `det_idx`: detection index used by the tracker

The `foot_point` is used for polygon occupancy because it represents a floor-plane location more accurately than the bounding-box center.

`seen_track_ids` records every ID ever observed. It is returned in the pipeline summary as `unique_track_ids`.

### 5.3 Zone analytics: [`zone_analytics.py`](../zone_analytics.py)

`ZoneAnalytics` owns all zone state.

```mermaid
stateDiagram-v2
    [*] --> Outside
    Outside --> Inside: foot_point enters polygon
    Inside --> PendingExit: foot_point leaves polygon
    PendingExit --> Inside: foot_point re-enters before debounce
    PendingExit --> Outside: outside for exit_debounce_sec
    Inside --> Outside: track missing longer than exit_grace_sec
    Inside --> Outside: finalize() at pipeline end
```

#### Polygon scaling

`config.yaml` zones are calibrated for a `720 x 404` reference frame. `scale_to_frame()` applies a proportional `sx` and `sy` transform when the actual frame is a different resolution. It is called once when the first frame appears.

#### Entry and exit

For each track:

1. `get_zones_for_point(track.foot_point)` checks each polygon with `cv2.pointPolygonTest()`.
2. The current set is compared with `_active_zones[track_id]`.
3. New zones create `_entry_time` and emit `ENTER`.
4. Missing zones begin `_pending_exit_since`.
5. An exit is committed only after `exit_debounce_sec`.
6. A stale track is closed after `exit_grace_sec`.

The debounce prevents a person walking across a polygon edge from generating rapid `ENTER/EXIT` churn.

#### Dwell

The current dwell for `(track_id, zone)` is:

```text
completed_dwell + (current_time - entry_time)
```

`_completed_dwell` stores completed visits. `_entry_time` stores the currently open visit. `get_cumulative_dwell()` sums them. Re-entering the same zone later adds a new visit to the completed total.

#### Trajectories

For every active track, `_update_trajectory()` applies exponential moving average smoothing:

```text
smoothed = alpha * current_center + (1 - alpha) * previous_smoothed
```

The trail is stored in a bounded `deque` with `trajectory_max_len`.

`ZoneAnalytics.update()` returns:

```python
{
    "events": [...],
    "person_zones": {track_id: [zone_names]},
    "zone_counts": {zone_name: count},
    "active_dwell": {track_id: {zone_name: dwell_seconds}},
    "trajectories": {track_id: [(x, y), ...]},
}
```

### 5.4 Pose and behavior: [`behavior.py`](../behavior.py)

`BehaviorAnalyzer` loads YOLOv8n-Pose and maintains temporal state.

#### Pose inference and caching

`estimate_poses()` runs pose inference when:

- it is the first eligible frame, or
- `pose_interval` has elapsed, or
- an active Track ID has no cached pose.

Pose inference returns 17-keypoint arrays with `(x, y, confidence)` values. `match_poses_to_tracks()` uses greedy highest-IoU matching:

1. Calculate IoU between every track box and pose box.
2. Keep candidates at or above `iou_threshold`.
3. Sort by IoU descending.
4. Pair each track and pose only once.

The cached pose dictionary is filtered to active Track IDs. This lets pose skeletons be reused across frames when `pose_interval > 1`.

#### Speed

`_compute_speed()` stores a short history of `(timestamp, foot_x, foot_y)` for each Track ID. It finds the oldest point within `speed_window_sec`, calculates distance / elapsed time, and returns pixels per second.

#### Action priority

`classify_person()` applies checks in this order:

1. Reaching / Hand Raised
2. Sitting / Crouching
3. Walking if speed is high enough
4. Standing

If pose keypoints are unavailable, only temporal speed is used.

The pose checks are geometry-based:

- **Reaching / Hand Raised:** a wrist is above a shoulder by `hand_raise_margin_px`, or a wrist reaches horizontally beyond the shoulder span.
- **Sitting / Crouching:** compressed hip-to-knee vertical distance or a knee flexion angle below `120 degrees`.
- **Walking:** foot speed is at least `walking_speed_px_per_sec`.
- **Standing:** foot speed is below the walking threshold.

#### Loitering

If a track has active dwell in any zone:

1. Find the zone with maximum dwell.
2. If dwell is at least `loitering_threshold_sec`, mark `is_loitering`.
3. Record `loitering_zone`.
4. Set `loitering_triggered=True` only the first time `(track_id, zone)` reaches the threshold.
5. Replace `Standing` or `Walking` with `Loitering`; preserve a more specific reaching/crouching action.

`BehaviorState` contains:

- `track_id`
- `action`
- `speed_px_per_sec`
- `is_loitering`
- `loitering_zone`
- `loitering_triggered`

### 5.5 Event logging: [`event_logger.py`](../event_logger.py)

`EventLogger.update()` performs two operations:

1. `record_zone_events()` logs zone transitions immediately.
2. `record_behaviors()` logs loitering triggers immediately and rate-limits repeated behavior states.

The behavior log decision is:

- First observed action: log it.
- Action changed and debounce elapsed: log it.
- Otherwise, log only when `log_interval_sec` has elapsed.

Every record has this schema:

```json
{
  "timestamp": "00:00:41.04",
  "track_id": 1,
  "zone": "Zone B - Cashier / Restricted",
  "action": "Zone Enter",
  "dwell_time_sec": 0.0,
  "event_category": "zone_transition"
}
```

`event_category` is one of:

- `zone_transition`
- `behavior`
- `loitering_alert`

`export_json()` and `export_csv()` create parent directories, write the records, and return the output paths.

### 5.6 Rendering: [`main.py`](../main.py)

`render_annotated_frame()` draws five top-level visual layers, with several sub-layers inside the track overlay:

1. Translucent polygon zones.
2. Smoothed trajectories.
3. Pose skeletons.
4. Bounding boxes, IDs, action labels, and dwell labels.
5. Top HUD with FPS, time, active count, and zone counts.

The function does not modify the original frame; it starts from `zone_analytics.draw_zones(frame)`, which copies the frame. Later drawing functions also copy or operate on the current annotated array.

`_draw_label_pill()` clamps labels inside frame bounds. `_show_fitted_preview()` creates a resizable window and uses `compute_fitted_preview_geometry()` to fit the preview within the Windows work area.

## 6. Data contracts between modules

Understanding the object shapes is the fastest way to understand the code.

| Boundary | Data passed |
|---|---|
| `VideoCapture` -> `run_pipeline` | raw BGR `np.ndarray` |
| `run_pipeline` -> `PersonDetector` | resized BGR frame |
| `PersonDetector` -> `PersonTracker` | `DetectionResult` |
| `PersonTracker` -> `ZoneAnalytics` | `list[TrackedPerson]` |
| `PersonTracker` -> `BehaviorAnalyzer` | `list[TrackedPerson]` |
| `ZoneAnalytics` -> `BehaviorAnalyzer` | `active_dwell` dictionary |
| `BehaviorAnalyzer` -> `run_pipeline` | `poses`, `dict[int, BehaviorState]` |
| `ZoneAnalytics` -> `EventLogger` | `zone_state` dictionary |
| `BehaviorAnalyzer` -> `EventLogger` | `behaviors` dictionary |
| `run_pipeline` -> renderer | tracks, zone state, poses, behaviors |

The two most important structures are:

```python
TrackedPerson(
    track_id=42,
    bbox=(x1, y1, x2, y2),
    confidence=0.82,
    center=(cx, cy),
    foot_point=(cx, y2),
    det_idx=3,
)
```

```python
BehaviorState(
    track_id=42,
    action="Walking",
    speed_px_per_sec=37.4,
    is_loitering=False,
    loitering_zone=None,
    loitering_triggered=False,
)
```

## 7. State ownership and lifetime

| Module | State it owns |
|---|---|
| `PersonDetector` | Loaded YOLO model and inference thresholds |
| `PersonTracker` | ByteTrack tracker and `seen_track_ids` |
| `ZoneAnalytics` | Active zones, entry times, completed dwell, pending exits, trajectories |
| `BehaviorAnalyzer` | Pose cache, frame counter, motion histories, alerted loitering pairs |
| `EventLogger` | Event list and last behavior log timestamp/action |
| `run_pipeline` | Frame counters, timing, writer, preview state, FPS samples |

State is intentionally local to each object. `run_pipeline()` does not store a global person table. When a Track ID disappears, each module prunes or closes its own state.

## 8. Configuration behavior

[`config.yaml`](../config.yaml) is the central source of defaults.

### Video

- `resize_width`: normalize input width, preserving aspect ratio.
- `frame_skip`: process every Nth frame.
- `max_frames`: optional hard cap.

### Detection

- `confidence_threshold`: default YOLO confidence.
- `iou_threshold`: YOLO NMS IoU.
- `imgsz`: inference input size.
- `device`: `cpu` or `cuda`.

### Tracking

- `track_high_thresh`: primary association threshold.
- `track_low_thresh`: low-score recovery threshold and detector override.
- `new_track_thresh`: threshold for creating a new track.
- `track_buffer`: frames to retain lost tracks.
- `match_thresh`: matching threshold.
- `fuse_score`: combine score and IoU.
- `trajectory_max_len`: trail length.

### Zones

Each zone needs:

- `name`
- `color` in BGR order
- `points`: at least three polygon vertices

### Behavior

- `pose_interval`: pose inference stride
- `keypoint_min_conf`: minimum keypoint confidence
- `walking_speed_px_per_sec`: walking threshold
- `hand_raise_margin_px`: raised wrist margin
- `loitering_threshold_sec`: dwell threshold

### Logging

- JSON and CSV paths
- `log_interval_sec`: repeated behavior log interval

## 9. Outputs and file lifecycle

| Output | Created by |
|---|---|
| Annotated MP4 | `cv2.VideoWriter` in `run_pipeline()` |
| H.264 MP4 | `_transcode_to_h264()` |
| `events.json` | `EventLogger.export_json()` |
| `events.csv` | `EventLogger.export_csv()` |
| Preview JPG | `run_pipeline()` after 4+ tracks and `video_t >= 2` |

`save_output=False` prevents the writer, event exports, and preview image. `--no-save` is useful for live preview and experiments.

The output MP4 is first written with OpenCV's `mp4v` codec, then `_transcode_to_h264()` uses `imageio_ffmpeg` and `libx264` to replace it with H.264/yuv420p output. If FFmpeg is unavailable or the transcode fails, the original MP4 remains.

## 10. Error handling and edge cases

- A missing config raises `FileNotFoundError`.
- An invalid config root raises `ValueError`.
- An unreadable source raises `RuntimeError`.
- A start offset beyond a file duration raises `ValueError`.
- A writer cannot open raises `RuntimeError`.
- An empty or invalid frame passed to detection or pose estimation raises `ValueError`.
- A zone with fewer than three vertices raises `ValueError`.
- An empty zone list raises `ValueError`.
- A live source with an invalid FPS gets a `15` fallback.
- A file source with an invalid FPS gets a `30` fallback.
- `duration_sec` and `max_frames` are limits, not guarantees of exact output duration because frame skipping and source timing affect the count.

The pipeline's `finally` block protects capture/writer cleanup, but it does not hide errors. Errors are allowed to propagate to the caller/CLI.

## 11. Module demo modes

Every core module has a `__main__` block for isolated testing:

| Command | What it demonstrates |
|---|---|
| `python utils/helpers.py` | Video metadata and suitability |
| `python detection.py` | Person detection preview |
| `python tracking.py` | ByteTrack IDs over a frame range |
| `python zone_analytics.py` | Zones, dwell, and trajectories |
| `python behavior.py` | Pose, actions, and loitering |
| `python event_logger.py` | JSON/CSV event export |
| `python utils/benchmark.py` | Stage timing and memory |

These demos use hard-coded frame ranges in some modules. They are useful for understanding individual stages, while `main.py` is the complete integration path.

## 12. Tests and validation

The [`tests/`](../tests/) directory is organized by phase:

- environment and video
- detection
- tracking
- zones
- entry/exit
- dwell
- trajectories
- pose
- behavior
- loitering
- logging
- pipeline
- performance

Run the suite from the project root:

```powershell
pytest -v tests\
```

For a focused check, run the test file that corresponds to the stage you changed. For example:

```powershell
pytest -v tests\test_phase13_pipeline.py
```

## 13. Recommended reading order

For the fastest understanding:

1. Read [`config.yaml`](../config.yaml).
2. Read [`main.py`](../main.py) from `run_pipeline()` downward.
3. Read [`detection.py`](../detection.py) and [`tracking.py`](../tracking.py).
4. Read [`zone_analytics.py`](../zone_analytics.py), especially `update()`.
5. Read [`behavior.py`](../behavior.py), especially `estimate_poses()`, `_compute_speed()`, and `classify_person()`.
6. Read [`event_logger.py`](../event_logger.py).
7. Read [`utils/helpers.py`](../utils/helpers.py).
8. Run a module demo, then run the complete pipeline.

The key mental model is:

```text
frame -> detection -> persistent track -> spatial state -> behavior state -> event/state -> render
```
