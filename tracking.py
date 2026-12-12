"""Multi-object tracking module using ByteTrack for persistent Track IDs."""

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import DetectionResult, PersonDetector
from utils.helpers import load_config


@dataclass
class TrackedPerson:
    """Single tracked person state for a given frame."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    center: tuple[int, int]
    foot_point: tuple[int, int]
    det_idx: int = -1


class SimpleBoxes:
    """Lightweight NumPy-backed boxes adapter compatible with Ultralytics BYTETracker."""

    def __init__(
        self,
        boxes_xyxy: np.ndarray,
        confidences: np.ndarray,
        class_ids: np.ndarray | None = None,
    ) -> None:
        self.xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(confidences, dtype=np.float32).reshape(-1)
        if class_ids is None:
            self.cls = np.zeros((len(self.conf),), dtype=np.float32)
        else:
            self.cls = np.asarray(class_ids, dtype=np.float32).reshape(-1)

        if len(self.xyxy) == 0:
            self.xywh = np.empty((0, 4), dtype=np.float32)
        else:
            widths = self.xyxy[:, 2] - self.xyxy[:, 0]
            heights = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + widths * 0.5
            cy = self.xyxy[:, 1] + heights * 0.5
            self.xywh = np.stack([cx, cy, widths, heights], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: np.ndarray) -> "SimpleBoxes":
        return SimpleBoxes(
            boxes_xyxy=self.xyxy[mask],
            confidences=self.conf[mask],
            class_ids=self.cls[mask],
        )


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Generate a consistent distinct BGR color for a Track ID."""
    palette = [
        (0, 215, 255),
        (50, 205, 50),
        (255, 165, 0),
        (255, 105, 180),
        (255, 255, 0),
        (147, 112, 219),
        (0, 140, 255),
        (60, 220, 220),
    ]
    return palette[track_id % len(palette)]


class PersonTracker:
    """Assign and retain persistent person IDs across frames using ByteTrack."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.50,
        track_buffer: int = 45,
        match_thresh: float = 0.80,
        fuse_score: bool = True,
    ) -> None:
        self.track_low_thresh = float(track_low_thresh)
        args = SimpleNamespace(
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=int(track_buffer),
            match_thresh=float(match_thresh),
            fuse_score=bool(fuse_score),
        )
        self.tracker = BYTETracker(args)
        self.seen_track_ids: set[int] = set()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PersonTracker":
        """Instantiate PersonTracker from the 'tracking' section of config.yaml."""
        trk_cfg = config.get("tracking", {})
        return cls(
            track_high_thresh=trk_cfg.get("track_high_thresh", 0.45),
            track_low_thresh=trk_cfg.get("track_low_thresh", 0.15),
            new_track_thresh=trk_cfg.get("new_track_thresh", 0.50),
            track_buffer=trk_cfg.get("track_buffer", 45),
            match_thresh=trk_cfg.get("match_thresh", 0.80),
            fuse_score=trk_cfg.get("fuse_score", True),
        )

    def update(
        self,
        detections: DetectionResult | tuple[np.ndarray, np.ndarray],
        frame: np.ndarray | None = None,
    ) -> list[TrackedPerson]:
        """Update tracker state with current frame detections and return active tracks."""
        if isinstance(detections, DetectionResult):
            boxes_obj = SimpleBoxes(
                boxes_xyxy=detections.boxes_xyxy,
                confidences=detections.confidences,
                class_ids=detections.class_ids,
            )
        else:
            boxes_xyxy, confidences = detections
            boxes_obj = SimpleBoxes(boxes_xyxy=boxes_xyxy, confidences=confidences)

        tracked_array = self.tracker.update(boxes_obj, img=frame)
        if tracked_array is None or len(tracked_array) == 0:
            return []

        tracks: list[TrackedPerson] = []
        for row in tracked_array:
            x1, y1, x2, y2, track_id, score, _cls, det_idx = row[:8]
            tid = int(track_id)
            self.seen_track_ids.add(tid)
            cx = int(round((float(x1) + float(x2)) * 0.5))
            cy = int(round((float(y1) + float(y2)) * 0.5))
            fy = int(round(float(y2)))
            tracks.append(
                TrackedPerson(
                    track_id=tid,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(score),
                    center=(cx, cy),
                    foot_point=(cx, fy),
                    det_idx=int(det_idx),
                )
            )

        tracks.sort(key=lambda item: item.track_id)
        return tracks


def draw_tracks(frame: np.ndarray, tracks: list[TrackedPerson]) -> np.ndarray:
    """Draw tracked bounding boxes, Track IDs, and center points on a frame copy."""
    annotated = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox]
        color = _track_color(track.track_id)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, track.center, 4, color, -1)
        label = f"ID #{track.track_id} ({track.confidence:.2f})"
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    frame_skip = int(cfg["video"].get("frame_skip", 1))

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    start_frame = 1850
    end_frame = 2050
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    preview_saved = False
    processed = 0
    for frame_idx in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (frame_idx - start_frame) % frame_skip != 0:
            continue

        # Pass tracker's low threshold so ByteTrack can use low-score detections for occlusion recovery
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        processed += 1

        if frame_idx >= 1960 and not preview_saved and len(tracks) >= 4:
            preview = draw_tracks(frame, tracks)
            out_path = Path("output/phase4_tracking_preview.jpg")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), preview)
            preview_saved = True
            print(f"Saved tracking preview at frame {frame_idx} with IDs: {[t.track_id for t in tracks]}")

    cap.release()
    print(f"Processed frames ({start_frame}-{end_frame}, skip={frame_skip}): {processed}")
    print(f"Total unique Track IDs assigned: {sorted(tracker.seen_track_ids)}")
