# VisionTrack AI — Computer Vision & Behavior Analytics Pipeline

A modular Python computer vision pipeline for multi-person detection, persistent tracking, virtual zone dwell-time analytics, pose-based human behavior recognition, and structured event logging on crowded indoor surveillance footage.

![Annotated Pipeline Preview](output/phase13_overlay_preview.jpg)

---

## 1. Project Overview & Objectives

This project simulates a crowded indoor floor monitoring system (such as a gaming floor, retail aisle, or lobby CCTV feed) capable of transforming raw video frames into actionable spatial and behavioral analytics.

**Core Engineering Objectives:**
1. **Person Detection & Persistent Tracking:** Detect all individuals per frame and retain consistent `Track ID`s across movement and brief partial/full occlusions.
2. **Zone-Based Movement & Dwell-Time Analytics:** Define multiple polygonal regions of interest (`Zone A`, `Zone B`), detect debounced `ENTER`/`EXIT` transitions, compute cumulative dwell time per `(track_id, zone)`, and draw smoothed center-point trajectory trails.
3. **Action & Behavior Recognition:** Extract 17-keypoint human pose skeletons and combine pose geometry with temporal motion to classify `Standing`, `Walking`, `Sitting / Crouching`, `Reaching / Hand Raised`, and configurable `Loitering` (`>= 15.0s`).
4. **Structured Event Logging & Visual Overlay:** Export deduplicated `events.json` and `events.csv` logs preserving all required schema fields and render a playable H.264 annotated MP4 video with live FPS telemetry.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Input Video (OpenCV VideoCapture)"] --> B["detection.py (PersonDetector - YOLOv8n)"]
    B -->|"Boxes + Low-Conf Candidates (>= 0.15)"| C["tracking.py (PersonTracker - ByteTrack)"]
    C -->|"Persistent TrackedPerson List"| D["zone_analytics.py (ZoneAnalytics)"]
    C -->|"Active TrackedPerson List"| E["behavior.py (BehaviorAnalyzer - YOLOv8n-Pose)"]
    D -->|"Zone Counts, Active Dwell, Trails"| E
    D -->|"Zone ENTER / EXIT Events"| F["event_logger.py (EventLogger)"]
    E -->|"Actions & Loitering Alerts"| F
    D --> G["main.py (render_annotated_frame + H.264 MP4)"]
    E --> G
    F --> H["output/events.json & output/events.csv"]
```

### Module Communication Flow
1. `main.py` reads `config.yaml`, decodes frames using OpenCV (`frame_skip = 4` -> `14.985 FPS` effective stream), and coordinates every stage.
2. `detection.py` (`PersonDetector`) runs COCO person-only (`classes=[0]`) inference at `tracker.track_low_thresh` (`0.15`) so low-confidence partial-occlusion boxes are preserved for ByteTrack.
3. `tracking.py` (`PersonTracker`) passes detections to `BYTETracker`, returning `TrackedPerson` objects with `track_id`, `bbox`, `center`, and floor-plane `foot_point`.
4. `zone_analytics.py` (`ZoneAnalytics`) tests each person's `foot_point` against configured `PolygonZone`s (`cv2.pointPolygonTest`), emits debounced `ENTER`/`EXIT` events, accumulates per-zone and cumulative dwell seconds, and maintains EMA-smoothed `center` trails.
5. `behavior.py` (`BehaviorAnalyzer`) extracts 17 COCO keypoints via `YOLOv8n-Pose` (only when `len(tracks) > 0`), matches skeletons to `Track ID`s via greedy 1-to-1 IoU pairing, computes sliding-window foot speed, and evaluates posture + configurable `loitering_threshold_sec`.
6. `event_logger.py` (`EventLogger`) logs zone transitions and loitering triggers immediately while rate-limiting repeated steady-state behaviors via `log_interval_sec`, then exports `events.json` and `events.csv`.

---

## 3. Technologies Used & Architectural Justification

The assignment allows choosing the most suitable stack for the project objectives and hardware constraints. On our target CPU-only laptop (`Intel Core i7-6600U`, `7.88 GB RAM`, no NVIDIA CUDA GPU), model choices were driven by inference speed, memory footprint, and occlusion stability:

| Component | Selected Stack | Alternatives Considered | Justification |
|---|---|---|---|
| **Language** | Python `3.12.9` | Python `3.9–3.11` | Meets `3.9+` requirement; clean ecosystem support across OpenCV, PyTorch, and Ultralytics. |
| **Person Detection** | `YOLOv8n` (`models/yolov8n.pt`, `6.2 MB`) | `YOLOv11n`, `RT-DETR` | Lightweight nano backbone delivers `80–122 ms/frame` on CPU with strong recall (`5/5` detections on crowded frames). Heavy transformer detectors (`RT-DETR`) are significantly slower on CPU-only systems. |
| **Multi-Object Tracking** | `ByteTrack` (`ultralytics.trackers.BYTETracker`) | `BoT-SORT`, `DeepSORT` | Associates **both** high-score and low-score detections without needing a separate heavy CNN Re-ID embedding network (as in `DeepSORT`), cutting tracking CPU overhead to `~2.0 ms/frame` while keeping memory under `470 MB`. |
| **Pose & Action** | `YOLOv8n-Pose` (`models/yolov8n-pose.pt`, `6.5 MB`) + Geometric & Temporal Rules | `MediaPipe`, `SlowFast` | Multi-person single-shot 17-keypoint detection (`~75 ms/frame` at `imgsz=480`) scales far better in crowds than running single-person `MediaPipe` per crop, and avoids the massive compute cost of 3D-CNNs (`SlowFast`) on CPU. |
| **Video & Spatial Math** | `OpenCV 5.1.0`, `NumPy 2.5.4`, `imageio-ffmpeg` | `Shapely`, `PyAV` | `cv2.pointPolygonTest` executes spatial checks in `~0.16 ms/frame`; `imageio-ffmpeg` ensures universal `H.264` (`yuv420p`) MP4 compatibility across Windows players and browsers. |

---

## 4. Folder Structure

```text
VisionTrack AI/
│
├── main.py                 # Full pipeline orchestration, HUD overlay, and H.264 MP4 writer
├── detection.py            # PersonDetector (YOLOv8n person-only detector)
├── tracking.py             # PersonTracker (ByteTrack wrapper + SimpleBoxes adapter)
├── zone_analytics.py       # PolygonZone, entry/exit debounce, cumulative dwell, EMA trails
├── behavior.py             # BehaviorAnalyzer (YOLOv8n-Pose + action & loitering logic)
├── event_logger.py         # EventLogger (rate-limited JSON & CSV exporter)
│
├── config.yaml             # Central configuration (paths, thresholds, polygon coordinates)
├── requirements.txt        # Python dependencies
├── README.md               # Technical documentation
├── .gitignore
│
├── input/
│   └── video.mp4           # Sample crowded indoor surveillance video
│
├── output/
│   ├── annotated_video.mp4       # 52.05s processed H.264 demo output
│   ├── events.json               # Structured JSON event log (306 events)
│   ├── events.csv                # Structured CSV event log
│   ├── benchmark_results.json    # Measured CPU stage latencies & FPS telemetry
│   └── phase13_overlay_preview.jpg
│
├── models/
│   ├── yolov8n.pt          # Auto-downloaded YOLOv8n detection weights (gitignored)
│   └── yolov8n-pose.pt     # Auto-downloaded YOLOv8n-Pose weights (gitignored)
│
├── utils/
│   ├── __init__.py
│   ├── helpers.py          # YAML loader, inspect_video, timestamp formatter, FPSMeter
│   └── benchmark.py        # Per-module latency, FPS, and RSS memory profiler
│
└── tests/
    ├── __init__.py
    └── test_phase1_env.py ... test_phase14_performance.py  (50 automated tests)
```

---

## 5. Dataset & Input Video Details

- **Source:** Public indoor multi-person footage [`store-aisle-detection.mp4`](https://github.com/intel-iot-devkit/sample-videos/raw/master/store-aisle-detection.mp4) from `intel-iot-devkit/sample-videos` (stored locally at `input/video.mp4`). Casino-specific footage is not mandatory; public multi-person indoor datasets such as `MOT17` or `TownCentre` can also be dropped into `input/video.mp4` and calibrated in `config.yaml`.
- **Measured Video Properties (`utils/helpers.py`):**
  - Resolution: `720 x 404`
  - Input Frame Rate: `59.94 FPS`
  - Total Frames: `3921` (`65.42 seconds`)
  - Codec: `h264`
- **Why Selected:** Features up to `5` simultaneous people in narrow indoor aisles with natural two-zone separation (`Left Aisle` vs `Right Aisle`), frequent partial occlusions behind shelves/displays/other shoppers, and real occurrences of walking, standing, crouching, reaching, and long dwell durations (`> 15s`).

---

## 6. Installation & Execution Instructions

### Installation (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

# CPU-only PyTorch (recommended on systems without NVIDIA GPU to avoid ~2.5 GB CUDA download)
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Running the Complete Pipeline
```powershell
# Default 52-second demo clip (t=8s..60s) -> output/annotated_video.mp4 + events.json/csv
python main.py --start-sec 8 --duration-sec 52

# Optional: watch live OpenCV preview window without overwriting output files (--fast = ~7.8 FPS CPU mode)
python main.py --start-sec 8 --duration-sec 52 --show --fast --no-save

# Optional: high-recall mode for dense wide-room / seated casino CCTV (imgsz=960, lower ByteTrack thresh)
python main.py --source "input\casino_floor.mp4" --crowded --output-video "output\casino_crowded_annotated.mp4"

# Optional: run real-time analytics from laptop webcam (0), mobile IP Webcam, or RTSP CCTV stream
python main.py --source 0 --fast --no-save
python main.py --source "http://<phone-ip>:8080/video" --fast --no-save
```

### Running Individual Modules & Verification
```powershell
python utils\helpers.py         # Inspect input video properties & suitability
python detection.py             # Test YOLOv8n person detection on crowded sample frame
python tracking.py              # Test ByteTrack ID retention across 200 frames
python zone_analytics.py        # Preview polygon zones, dwell timers & trajectory trails
python behavior.py              # Test pose estimation, actions & 15s loitering trigger
python event_logger.py          # Test JSON/CSV export on sample window
python utils\benchmark.py       # Measure per-module latency, FPS & RAM on current hardware
pytest -v tests\                # Run all 50 automated unit & integration tests
```

---

## 7. Module Logic & Event Schema

### Detection & Tracking (`detection.py`, `tracking.py`)
- Filters YOLO output strictly to COCO `class_id = 0` (`person`), ignoring shelves, bowls, and indoor clutter.
- Feeds both high-confidence (`>= 0.45`) and low-confidence (`0.15–0.45`) candidates into ByteTrack's two-stage Hungarian linear assignment (`lap`) coupled with a Kalman filter (`track_buffer = 45` frames).

### Zone Analytics (`zone_analytics.py`)
- Defines two perspective-aligned 4-vertex trapezoids in `config.yaml` (with automatic `scale_to_frame()` scaling for any video resolution):
  - `Zone A - Gaming Table` (Left Aisle): `[[20, 100], [300, 100], [250, 404], [5, 404]]`
  - `Zone B - Cashier / Restricted` (Right Aisle): `[[330, 105], [670, 105], [700, 404], [370, 404]]`
- Evaluates bottom-center `foot_point` via `cv2.pointPolygonTest` for accurate floor-plane occupancy.
- Computes cumulative dwell time per `(track_id, zone)`: `completed_dwell + (current_time - entry_time)`, pausing cleanly when outside and summing across re-entries.
- Applies Exponential Moving Average (`alpha = 0.55`) over a bounded `deque(maxlen=30)` of center points to render jitter-free tapered trajectory trails for active individuals.

### Pose & Behavior Recognition (`behavior.py`)
- Distinguishes explicitly between **pose estimation** (`YOLOv8n-Pose` 17 keypoints), **single-frame pose rules** (`Reaching / Hand Raised`, `Sitting / Crouching`), and **temporal analysis** (sliding-window speed for `Walking` vs `Standing`, and zone dwell `>= 15.0s` for `Loitering`).
- Note on `Sitting / Crouching`: Evaluated via hip-to-knee vertical compression (`thigh_dy < 0.45 * torso_dy`) or knee flexion angle (`< 120 deg`) only when hip and knee keypoints exceed `keypoint_min_conf = 0.35`.

### Structured Event Logging (`event_logger.py`)
Every record in `output/events.json` and `output/events.csv` preserves all five company-required fields plus an `event_category` field (`zone_transition`, `behavior`, `loitering_alert`):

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

---

## 8. Occlusion & Low-Light ID Switch Mitigation

### Minimizing ID Switches During Crowd Occlusion
1. **Two-Stage ByteTrack Association:** Passing `conf_threshold = 0.15` to `PersonDetector` allows ByteTrack Stage 2 to match partially occluded people (`0.15 <= conf < 0.45`) with active tracks using IoU instead of dropping them or creating duplicate IDs.
2. **Kalman Filter Motion Prediction & `track_buffer = 45`:** Temporarily hidden individuals move into `lost_stracks` rather than being deleted immediately; predicted bounding boxes allow Stage 1 recovery when the person re-emerges.
3. **Zone Exit Debounce & Grace Buffers:** `exit_debounce_sec = 0.5s` suppresses 1–2 frame bounding-box jitter along polygon edges, while `exit_grace_sec = 1.5s` prevents false `EXIT -> ENTER` churn during brief tracking gaps.

### Minimizing ID Switches in Low-Light Conditions
*Note: The current sample video is well-lit indoor retail footage, so low-light preprocessing is documented as a practical extension rather than an active transform in the default pipeline.*
1. **Lower Detection & High-Match Thresholds:** In dim CCTV feeds, detector confidences drop; lowering `track_high_thresh` (e.g., `0.45 -> 0.30`) and `track_low_thresh` (`0.15 -> 0.10`), and optionally setting `fuse_score: false` in ByteTrack, relies more on spatial IoU and Kalman motion than degraded confidence scores.
2. **Adaptive Contrast Enhancement:** Applying lightweight CLAHE (Contrast Limited Adaptive Histogram Equalization on the L-channel in LAB space) or gamma correction prior to inference improves person edge visibility in dark corners without re-training.
3. **Tracker Transition to Appearance + Motion (BoT-SORT) or Thermal/IR:** If heavy shadows persist, integrating Re-ID embeddings (`BoT-SORT` with Re-ID) or infrared/night-vision cameras alongside temporal smoothing reduces cross-person ID swaps.

---

## 9. Measured Performance Benchmarks (Actual Hardware)

All measurements were recorded directly on the development machine using `utils/benchmark.py` (`30` crowded frames starting at `t=35.0s`, `~4.8–5.0` people/frame) and `main.py`:

- **CPU:** `Intel(R) Core(TM) i7-6600U CPU @ 2.60GHz`
- **RAM:** `7.88 GB`
- **Accelerator:** None (CPU-only `torch 2.15.0+cpu`, `cuda: False`)

| Profile | Measured FPS | Latency / Frame | Detection | Tracking | Zones | Pose & Behavior | Render & Log | Peak RSS RAM |
|---|---|---|---|---|---|---|---|---|
| **Config A (Default)** `det=640, pose=480, interval=1` | **4.83 FPS** | `206.83 ms` | `121.72 ms` | `2.06 ms` | `0.16 ms` | `75.60 ms` | `7.29 ms` | `435.7 MB` |
| **Config B (Pose Stride)** `det=640, pose=480, interval=2` | **6.75 FPS** | `148.14 ms` | `102.41 ms` | `2.00 ms` | `0.18 ms` | `36.26 ms` | `7.29 ms` | `464.8 MB` |
| **Config C (Fast CPU)** `det=480, pose=480, interval=2` | **7.81 FPS** | `127.92 ms` | `80.49 ms` | `2.02 ms` | `0.16 ms` | `38.72 ms` | `6.53 ms` | `449.9 MB` |

**End-to-End 52-Second Demo Execution (`main.py --start-sec 8 --duration-sec 52`, Config A):**
- Processed `780` frames (`frame_skip = 4`, output `14.985 FPS`, `52.05s` duration) in `159.09s` wall time (**`4.90 FPS` average**).
- Assigned `8` unique Track IDs across the 52s crowded feed and logged `306` structured events (`Zone Enter: 8`, `Zone Exit: 8`, `Standing: 85`, `Walking: 62`, `Sitting / Crouching: 30`, `Reaching / Hand Raised: 30`, `Loitering: 83`).
- **Automated Test Verification:** `pytest -v tests\` passed **`50 / 50`** tests.

---

## 10. Limitations & Multi-Camera Optimization Roadmap

### Current Limitations
- **CPU-Bound Throughput:** `95.4%` of per-frame time in Config A is neural inference (`Detection 58.8% + Pose 36.6%`). At `4.83–7.81 FPS`, a CPU-only laptop cannot process multiple concurrent real-time CCTV feeds (`>= 15–30 FPS` per stream).
- **Static 2D Camera Calibration:** Polygon zone coordinates are calibrated in 2D pixel space for a fixed camera; pan-tilt-zoom (PTZ) motion or camera relocation requires updating `config.yaml` (or homography mapping).
- **Rule-Based Pose Actions:** Pose geometry heuristics work transparently for `Reaching`, `Sitting / Crouching`, `Walking`, and `Standing`, but lack temporal sequence modeling for subtle actions (e.g., hand-to-pocket concealment or card dealing) without labeled training data.

### Multi-Camera Real-Time Optimization Roadmap
1. **Stage 1 — ONNX Runtime (CPU / Edge):** Export `yolov8n.pt` and `yolov8n-pose.pt` to `.onnx` (`yolo export model=yolov8n.pt format=onnx`) to leverage graph optimization and INT8/FP32 execution providers without PyTorch Python overhead.
2. **Stage 2 — NVIDIA TensorRT (Single-GPU Server):** Compile models into TensorRT `.engine` files with FP16 or INT8 calibration for layer fusion and CUDA kernel acceleration, multiplying single-stream throughput far beyond real-time `30 FPS`.
3. **Stage 3 — NVIDIA DeepStream (Multi-Camera Production):** Deploy an asynchronous GStreamer-based DeepStream pipeline (`nvurisrcbin` $\rightarrow$ hardware `NVDEC` decode $\rightarrow$ `nvstreammux` dynamic batching across N RTSP cameras $\rightarrow$ `nvinfer` TensorRT detection/pose $\rightarrow$ `nvtracker` DCF/NvDeepSORT $\rightarrow$ Kafka/JSON telemetry broker) to scale to 8–32+ simultaneous casino or retail CCTV streams per GPU node.
