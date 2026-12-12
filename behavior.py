"""Pose estimation and human behavior recognition module."""

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson, draw_tracks
from utils.helpers import load_config
from zone_analytics import ZoneAnalytics


# Standard COCO 17-keypoint indices used by YOLOv8-Pose
KEYPOINT_NOSE = 0
KEYPOINT_LEFT_EYE = 1
KEYPOINT_RIGHT_EYE = 2
KEYPOINT_LEFT_EAR = 3
KEYPOINT_RIGHT_EAR = 4
KEYPOINT_LEFT_SHOULDER = 5
KEYPOINT_RIGHT_SHOULDER = 6
KEYPOINT_LEFT_ELBOW = 7
KEYPOINT_RIGHT_ELBOW = 8
KEYPOINT_LEFT_WRIST = 9
KEYPOINT_RIGHT_WRIST = 10
KEYPOINT_LEFT_HIP = 11
KEYPOINT_RIGHT_HIP = 12
KEYPOINT_LEFT_KNEE = 13
KEYPOINT_RIGHT_KNEE = 14
KEYPOINT_LEFT_ANKLE = 15
KEYPOINT_RIGHT_ANKLE = 16

SKELETON_EDGES: list[tuple[int, int]] = [
    (KEYPOINT_LEFT_SHOULDER, KEYPOINT_RIGHT_SHOULDER),
    (KEYPOINT_LEFT_SHOULDER, KEYPOINT_LEFT_ELBOW),
    (KEYPOINT_LEFT_ELBOW, KEYPOINT_LEFT_WRIST),
    (KEYPOINT_RIGHT_SHOULDER, KEYPOINT_RIGHT_ELBOW),
    (KEYPOINT_RIGHT_ELBOW, KEYPOINT_RIGHT_WRIST),
    (KEYPOINT_LEFT_SHOULDER, KEYPOINT_LEFT_HIP),
    (KEYPOINT_RIGHT_SHOULDER, KEYPOINT_RIGHT_HIP),
    (KEYPOINT_LEFT_HIP, KEYPOINT_RIGHT_HIP),
    (KEYPOINT_LEFT_HIP, KEYPOINT_LEFT_KNEE),
    (KEYPOINT_LEFT_KNEE, KEYPOINT_LEFT_ANKLE),
    (KEYPOINT_RIGHT_HIP, KEYPOINT_RIGHT_KNEE),
    (KEYPOINT_RIGHT_KNEE, KEYPOINT_RIGHT_ANKLE),
]

BEHAVIOR_COLORS: dict[str, tuple[int, int, int]] = {
    "Reaching / Hand Raised": (0, 165, 255),  # Orange
    "Sitting / Crouching": (255, 0, 255),     # Magenta
    "Walking": (0, 255, 0),                   # Green
    "Standing": (255, 255, 0),                # Cyan
    "Loitering": (0, 0, 255),                 # Red
}


@dataclass
class BehaviorState:
    """Behavior classification output for a single tracked person on a frame."""

    track_id: int
    action: str
    speed_px_per_sec: float
    is_loitering: bool = False
    loitering_zone: str | None = None
    loitering_triggered: bool = False


def compute_iou(
    box_a: tuple[float, float, float, float] | np.ndarray,
    box_b: tuple[float, float, float, float] | np.ndarray,
) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def match_poses_to_tracks(
    tracks: list[TrackedPerson],
    pose_boxes: np.ndarray,
    pose_keypoints: np.ndarray,
    iou_threshold: float = 0.30,
) -> dict[int, np.ndarray]:
    """Match detected pose skeletons to active Track IDs using greedy highest-IoU pairing."""
    if not tracks or len(pose_boxes) == 0 or len(pose_keypoints) == 0:
        return {}

    candidates: list[tuple[float, int, int]] = []
    for track_idx, track in enumerate(tracks):
        for pose_idx, pbox in enumerate(pose_boxes):
            iou = compute_iou(track.bbox, pbox)
            if iou >= iou_threshold:
                candidates.append((iou, track_idx, pose_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched: dict[int, np.ndarray] = {}
    used_tracks: set[int] = set()
    used_poses: set[int] = set()

    for _iou, track_idx, pose_idx in candidates:
        if track_idx in used_tracks or pose_idx in used_poses:
            continue
        used_tracks.add(track_idx)
        used_poses.add(pose_idx)
        tid = tracks[track_idx].track_id
        matched[tid] = pose_keypoints[pose_idx]

    return matched


def _is_valid_kpt(kpts: np.ndarray, idx: int, min_conf: float) -> bool:
    """Return True if keypoint index is within bounds and meets confidence threshold."""
    return 0 <= idx < len(kpts) and float(kpts[idx, 2]) >= min_conf


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle (in degrees) at vertex b formed by points a-b-c."""
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cos_val = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


class BehaviorAnalyzer:
    """Estimate human pose keypoints and classify behaviors (including loitering) per Track ID."""

    def __init__(
        self,
        pose_model_path: str | Path = "models/yolov8n-pose.pt",
        pose_confidence: float = 0.30,
        pose_imgsz: int = 480,
        device: str = "cpu",
        pose_interval: int = 1,
        keypoint_min_conf: float = 0.35,
        walking_speed_px_per_sec: float = 25.0,
        hand_raise_margin_px: float = 10.0,
        loitering_threshold_sec: float = 15.0,
        speed_window_sec: float = 0.6,
    ) -> None:
        self.pose_model_path = str(pose_model_path)
        self.pose_confidence = float(pose_confidence)
        self.pose_imgsz = int(pose_imgsz)
        self.device = str(device)
        self.pose_interval = max(1, int(pose_interval))
        self.keypoint_min_conf = float(keypoint_min_conf)
        self.walking_speed_px_per_sec = float(walking_speed_px_per_sec)
        self.hand_raise_margin_px = float(hand_raise_margin_px)
        self.loitering_threshold_sec = float(loitering_threshold_sec)
        self.speed_window_sec = float(speed_window_sec)

        self.pose_model = YOLO(self.pose_model_path)
        self._frame_counter = 0
        self._cached_poses: dict[int, np.ndarray] = {}
        self._motion_history: dict[int, deque[tuple[float, float, float]]] = {}
        self._alerted_loitering: set[tuple[int, str]] = set()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BehaviorAnalyzer":
        """Instantiate BehaviorAnalyzer from 'behavior' and 'detection' sections of config.yaml."""
        beh_cfg = config.get("behavior", {})
        det_cfg = config.get("detection", {})
        return cls(
            pose_model_path=beh_cfg.get("pose_model_path", "models/yolov8n-pose.pt"),
            pose_confidence=beh_cfg.get("pose_confidence", 0.30),
            pose_imgsz=beh_cfg.get("pose_imgsz", 480),
            device=det_cfg.get("device", "cpu"),
            pose_interval=beh_cfg.get("pose_interval", 1),
            keypoint_min_conf=beh_cfg.get("keypoint_min_conf", 0.35),
            walking_speed_px_per_sec=beh_cfg.get("walking_speed_px_per_sec", 25.0),
            hand_raise_margin_px=beh_cfg.get("hand_raise_margin_px", 10.0),
            loitering_threshold_sec=beh_cfg.get("loitering_threshold_sec", 15.0),
        )

    def estimate_poses(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
    ) -> dict[int, np.ndarray]:
        """Run YOLOv8-Pose on frame (when tracks exist) and attach (17, 3) keypoints by Track ID."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy array.")

        if not tracks:
            return {}

        self._frame_counter += 1
        active_ids = {t.track_id for t in tracks}
        run_inference = (self._frame_counter - 1) % self.pose_interval == 0 or any(
            tid not in self._cached_poses for tid in active_ids
        )

        if run_inference:
            result = self.pose_model.predict(
                source=frame,
                conf=self.pose_confidence,
                imgsz=self.pose_imgsz,
                device=self.device,
                verbose=False,
            )[0]
            if result.keypoints is not None and len(result.boxes) > 0:
                pose_boxes = result.boxes.xyxy.cpu().numpy()
                pose_kpts = result.keypoints.data.cpu().numpy()
                matched = match_poses_to_tracks(tracks, pose_boxes, pose_kpts)
                self._cached_poses.update(matched)

        self._cached_poses = {
            tid: kpts for tid, kpts in self._cached_poses.items() if tid in active_ids
        }
        return dict(self._cached_poses)

    def _compute_speed(self, track: TrackedPerson, timestamp_sec: float) -> float:
        """Compute temporal movement speed (px/sec) over a short sliding window."""
        tid = track.track_id
        history = self._motion_history.setdefault(tid, deque(maxlen=25))
        fx, fy = float(track.foot_point[0]), float(track.foot_point[1])
        history.append((float(timestamp_sec), fx, fy))

        if len(history) < 2:
            return 0.0

        ref_t, ref_x, ref_y = history[0]
        for t_val, x_val, y_val in history:
            if timestamp_sec - t_val <= self.speed_window_sec:
                ref_t, ref_x, ref_y = t_val, x_val, y_val
                break

        dt = float(timestamp_sec) - ref_t
        if dt <= 1e-4:
            return 0.0

        dist = math.hypot(fx - ref_x, fy - ref_y)
        if dist < 6.0 and dt < 0.3:
            return 0.0
        return dist / dt

    def _is_reaching_or_hand_raised(self, kpts: np.ndarray, bbox_height: float) -> bool:
        """Detect raised hand above shoulder or extended lateral/forward arm reach."""
        conf = self.keypoint_min_conf
        torso_h = max(35.0, bbox_height * 0.35)

        if _is_valid_kpt(kpts, KEYPOINT_LEFT_SHOULDER, conf) and _is_valid_kpt(
            kpts, KEYPOINT_RIGHT_SHOULDER, conf
        ):
            shoulder_span = abs(
                float(kpts[KEYPOINT_LEFT_SHOULDER, 0]) - float(kpts[KEYPOINT_RIGHT_SHOULDER, 0])
            )
        else:
            shoulder_span = max(20.0, bbox_height * 0.18)

        arm_pairs = [
            (KEYPOINT_LEFT_SHOULDER, KEYPOINT_LEFT_WRIST),
            (KEYPOINT_RIGHT_SHOULDER, KEYPOINT_RIGHT_WRIST),
        ]
        for sh_idx, wr_idx in arm_pairs:
            if not (_is_valid_kpt(kpts, sh_idx, conf) and _is_valid_kpt(kpts, wr_idx, conf)):
                continue
            sh_x, sh_y = float(kpts[sh_idx, 0]), float(kpts[sh_idx, 1])
            wr_x, wr_y = float(kpts[wr_idx, 0]), float(kpts[wr_idx, 1])

            if wr_y < sh_y - self.hand_raise_margin_px:
                return True

            horiz_reach = abs(wr_x - sh_x)
            if horiz_reach > max(26.0, shoulder_span * 1.15) and wr_y <= sh_y + 0.45 * torso_h:
                return True

        return False

    def _is_sitting_or_crouching(self, kpts: np.ndarray) -> bool:
        """Detect bent-knee posture using hip-to-knee compression or knee flexion angle."""
        conf = self.keypoint_min_conf
        side_triplets = [
            (KEYPOINT_LEFT_SHOULDER, KEYPOINT_LEFT_HIP, KEYPOINT_LEFT_KNEE, KEYPOINT_LEFT_ANKLE),
            (KEYPOINT_RIGHT_SHOULDER, KEYPOINT_RIGHT_HIP, KEYPOINT_RIGHT_KNEE, KEYPOINT_RIGHT_ANKLE),
        ]

        compressed_checks: list[bool] = []
        for sh_idx, hip_idx, knee_idx, ankle_idx in side_triplets:
            if not (
                _is_valid_kpt(kpts, sh_idx, conf)
                and _is_valid_kpt(kpts, hip_idx, conf)
                and _is_valid_kpt(kpts, knee_idx, conf)
            ):
                continue

            torso_dy = float(kpts[hip_idx, 1]) - float(kpts[sh_idx, 1])
            thigh_dy = float(kpts[knee_idx, 1]) - float(kpts[hip_idx, 1])
            if torso_dy > 15.0 and thigh_dy < 0.45 * torso_dy:
                compressed_checks.append(True)
                continue

            if _is_valid_kpt(kpts, ankle_idx, conf):
                angle = _joint_angle_deg(kpts[hip_idx], kpts[knee_idx], kpts[ankle_idx])
                if angle < 120.0:
                    compressed_checks.append(True)
                    continue

            compressed_checks.append(False)

        return bool(compressed_checks) and any(compressed_checks)

    def classify_person(
        self,
        track: TrackedPerson,
        keypoints: np.ndarray | None,
        timestamp_sec: float,
        zone_dwell_map: dict[str, float] | None = None,
    ) -> BehaviorState:
        """Classify behavior for a tracked person, including configurable loitering alerts."""
        speed = self._compute_speed(track, timestamp_sec)
        bbox_h = max(1.0, float(track.bbox[3] - track.bbox[1]))

        if keypoints is not None:
            if self._is_reaching_or_hand_raised(keypoints, bbox_h):
                action = "Reaching / Hand Raised"
            elif self._is_sitting_or_crouching(keypoints):
                action = "Sitting / Crouching"
            elif speed >= self.walking_speed_px_per_sec:
                action = "Walking"
            else:
                action = "Standing"
        else:
            action = "Walking" if speed >= self.walking_speed_px_per_sec else "Standing"

        is_loitering = False
        loitering_zone: str | None = None
        loitering_triggered = False

        if zone_dwell_map:
            max_zone, max_dwell = max(zone_dwell_map.items(), key=lambda kv: kv[1])
            if max_dwell >= self.loitering_threshold_sec:
                is_loitering = True
                loitering_zone = max_zone
                alert_key = (track.track_id, max_zone)
                if alert_key not in self._alerted_loitering:
                    self._alerted_loitering.add(alert_key)
                    loitering_triggered = True
                # Flag general locomotion/standing as Loitering while preserving specific reach/crouch poses
                if action in {"Standing", "Walking"}:
                    action = "Loitering"

        return BehaviorState(
            track_id=track.track_id,
            action=action,
            speed_px_per_sec=round(speed, 1),
            is_loitering=is_loitering,
            loitering_zone=loitering_zone,
            loitering_triggered=loitering_triggered,
        )

    def update(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        timestamp_sec: float,
        active_dwell: dict[int, dict[str, float]] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, BehaviorState]]:
        """Run pose estimation and dynamic behavior + loitering classification for active tracks."""
        poses = self.estimate_poses(frame, tracks)
        active_ids = {t.track_id for t in tracks}
        self._motion_history = {
            tid: hist for tid, hist in self._motion_history.items() if tid in active_ids
        }

        behaviors: dict[int, BehaviorState] = {}
        for track in tracks:
            tid = track.track_id
            dwell_map = active_dwell.get(tid) if active_dwell is not None else None
            behaviors[tid] = self.classify_person(
                track=track,
                keypoints=poses.get(tid),
                timestamp_sec=timestamp_sec,
                zone_dwell_map=dwell_map,
            )

        return poses, behaviors


def draw_poses(
    frame: np.ndarray,
    poses: dict[int, np.ndarray],
    min_conf: float = 0.35,
) -> np.ndarray:
    """Draw 17-keypoint skeletons and joint dots onto a frame copy."""
    annotated = frame.copy()
    for keypoints in poses.values():
        if keypoints.shape[0] < 17:
            continue

        for idx_a, idx_b in SKELETON_EDGES:
            xa, ya, ca = keypoints[idx_a]
            xb, yb, cb = keypoints[idx_b]
            if ca >= min_conf and cb >= min_conf:
                cv2.line(
                    annotated,
                    (int(round(xa)), int(round(ya))),
                    (int(round(xb)), int(round(yb))),
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        for x, y, conf in keypoints:
            if conf >= min_conf:
                cv2.circle(annotated, (int(round(x)), int(round(y))), 3, (0, 255, 255), -1)

    return annotated


def draw_behaviors(
    frame: np.ndarray,
    tracks: list[TrackedPerson],
    behaviors: dict[int, BehaviorState],
) -> np.ndarray:
    """Draw real-time action/behavior labels and loitering alerts above bounding boxes."""
    annotated = frame.copy()
    for track in tracks:
        state = behaviors.get(track.track_id)
        if state is None:
            continue
        x1, y1, _x2, _y2 = [int(round(v)) for v in track.bbox]
        color = BEHAVIOR_COLORS.get(state.action, (255, 255, 255))
        text = state.action
        if state.is_loitering and state.action != "Loitering":
            text = f"{state.action} [LOITER]"
            color = (0, 0, 255)
        label_y = max(36, y1 - 24)
        cv2.putText(
            annotated,
            text,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    zone_analytics = ZoneAnalytics.from_config(cfg)
    behavior = BehaviorAnalyzer.from_config(cfg)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    frame_skip = 6

    # Run frames 500..1700 (~8.3s..28.3s) so active shoppers cross the 15.0s loitering threshold
    start_frame, end_frame = 500, 1700
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    loiter_alerts: list[str] = []
    preview_saved = False
    last_t = start_frame / fps

    for frame_idx in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (frame_idx - start_frame) % frame_skip != 0:
            continue

        video_t = frame_idx / fps
        last_t = video_t
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        zone_state = zone_analytics.update(tracks, timestamp_sec=video_t)
        poses, states = behavior.update(
            frame,
            tracks,
            timestamp_sec=video_t,
            active_dwell=zone_state["active_dwell"],
        )

        for tid, st in states.items():
            if st.loitering_triggered:
                dwell_val = zone_state["active_dwell"][tid][st.loitering_zone]
                msg = f"t={video_t:.2f}s | ID #{tid} LOITERING in {st.loitering_zone} (dwell={dwell_val:.2f}s)"
                loiter_alerts.append(msg)
                print("ALERT:", msg)

        if not preview_saved and any(st.is_loitering for st in states.values()):
            vis = zone_analytics.draw_zones(frame, zone_counts=zone_state["zone_counts"])
            vis = draw_tracks(vis, tracks)
            vis = draw_poses(vis, poses, min_conf=behavior.keypoint_min_conf)
            vis = draw_behaviors(vis, tracks, states)
            out_path = Path("output/phase11_loitering_preview.jpg")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), vis)
            preview_saved = True

    cap.release()
    zone_analytics.finalize(last_t)
    print(f"Total loitering alerts triggered (threshold={behavior.loitering_threshold_sec}s): {len(loiter_alerts)}")
