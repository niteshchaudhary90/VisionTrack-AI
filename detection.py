"""Person detection module powered by Ultralytics YOLOv8."""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import load_config


PERSON_CLASS_ID = 0


@dataclass
class DetectionResult:
    """Container for per-frame person detections."""

    boxes_xyxy: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray
    raw_boxes: Any

    def __len__(self) -> int:
        return int(self.boxes_xyxy.shape[0])


class PersonDetector:
    """Detect people in video frames using a pretrained YOLO model."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.model = YOLO(self.model_path)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PersonDetector":
        """Instantiate PersonDetector from the 'detection' section of config.yaml."""
        det_cfg = config.get("detection", {})
        return cls(
            model_path=det_cfg.get("model_path", "models/yolov8n.pt"),
            conf_threshold=det_cfg.get("confidence_threshold", 0.35),
            iou_threshold=det_cfg.get("iou_threshold", 0.45),
            imgsz=det_cfg.get("imgsz", 640),
            device=det_cfg.get("device", "cpu"),
        )

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float | None = None,
    ) -> DetectionResult:
        """Run person-only detection on a single BGR frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy array.")

        effective_conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        results = self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=effective_conf,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        raw_boxes = results[0].boxes.cpu().numpy()
        if len(raw_boxes) == 0:
            return DetectionResult(
                boxes_xyxy=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                class_ids=np.empty((0,), dtype=np.int32),
                raw_boxes=raw_boxes,
            )

        return DetectionResult(
            boxes_xyxy=raw_boxes.xyxy.astype(np.float32),
            confidences=raw_boxes.conf.astype(np.float32),
            class_ids=raw_boxes.cls.astype(np.int32),
            raw_boxes=raw_boxes,
        )


def draw_detections(
    frame: np.ndarray,
    detections: DetectionResult,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw bounding boxes and confidence labels onto a copy of the frame."""
    annotated = frame.copy()
    for box, conf in zip(detections.boxes_xyxy, detections.confidences):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"Person {conf:.2f}"
        cv2.putText(
            annotated,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    detector = PersonDetector.from_config(cfg)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    sample_frame_idx = 1960
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_frame_idx)
    ok, sample_frame = cap.read()
    cap.release()

    if not ok or sample_frame is None:
        raise RuntimeError(f"Could not read sample frame {sample_frame_idx}")

    # Warm up once, then measure detection latency on the sample frame
    _ = detector.detect(sample_frame)
    start = time.perf_counter()
    det = detector.detect(sample_frame)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    preview = draw_detections(sample_frame, det)
    output_path = Path("output/phase3_detection_preview.jpg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), preview)

    print(f"Detected people on frame {sample_frame_idx}: {len(det)}")
    print(f"Confidences: {[round(float(c), 3) for c in det.confidences]}")
    print(f"Inference time: {elapsed_ms:.1f} ms (~{1000.0 / elapsed_ms:.2f} FPS)")
    print(f"Saved preview image to: {output_path}")
