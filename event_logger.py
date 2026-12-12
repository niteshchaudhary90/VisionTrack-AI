"""Structured event logging module for JSON and CSV analytics export."""

import csv
from pathlib import Path
import json
import sys
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BehaviorAnalyzer, BehaviorState
from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson
from utils.helpers import format_timestamp, load_config
from zone_analytics import ZoneAnalytics, ZoneEvent


REQUIRED_EVENT_FIELDS = (
    "timestamp",
    "track_id",
    "zone",
    "action",
    "dwell_time_sec",
)
CSV_FIELDNAMES = REQUIRED_EVENT_FIELDS + ("event_category",)


class EventLogger:
    """Collect, deduplicate, and export structured zone & behavior events to JSON and CSV."""

    def __init__(
        self,
        json_path: str | Path = "output/events.json",
        csv_path: str | Path = "output/events.csv",
        log_interval_sec: float = 1.0,
        transition_debounce_sec: float = 0.25,
    ) -> None:
        self.json_path = Path(json_path)
        self.csv_path = Path(csv_path)
        self.log_interval_sec = max(0.0, float(log_interval_sec))
        self.transition_debounce_sec = max(0.0, float(transition_debounce_sec))

        self.events: list[dict[str, Any]] = []
        self._last_behavior_log: dict[int, tuple[str, float]] = {}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EventLogger":
        """Instantiate EventLogger from the 'logging' section of config.yaml."""
        log_cfg = config.get("logging", {})
        return cls(
            json_path=log_cfg.get("events_json_path", "output/events.json"),
            csv_path=log_cfg.get("events_csv_path", "output/events.csv"),
            log_interval_sec=log_cfg.get("log_interval_sec", 1.0),
        )

    def _append_record(
        self,
        timestamp: str,
        track_id: int,
        zone: str,
        action: str,
        dwell_time_sec: float,
        event_category: str,
    ) -> dict[str, Any]:
        """Validate and append a single structured event record."""
        record = {
            "timestamp": str(timestamp),
            "track_id": int(track_id),
            "zone": str(zone),
            "action": str(action),
            "dwell_time_sec": round(float(dwell_time_sec), 2),
            "event_category": str(event_category),
        }
        self.events.append(record)
        return record

    def record_zone_events(self, zone_events: list[ZoneEvent]) -> list[dict[str, Any]]:
        """Record Zone ENTER and Zone EXIT transitions immediately."""
        added: list[dict[str, Any]] = []
        for ev in zone_events:
            action_label = "Zone Enter" if ev.event_type == "ENTER" else "Zone Exit"
            added.append(
                self._append_record(
                    timestamp=ev.timestamp,
                    track_id=ev.track_id,
                    zone=ev.zone,
                    action=action_label,
                    dwell_time_sec=ev.dwell_time_sec,
                    event_category="zone_transition",
                )
            )
        return added

    def record_behaviors(
        self,
        tracks: list[TrackedPerson],
        behaviors: dict[int, BehaviorState],
        person_zones: dict[int, list[str]],
        active_dwell: dict[int, dict[str, float]],
        timestamp_sec: float,
    ) -> list[dict[str, Any]]:
        """Record loitering triggers immediately and rate-limit repeated behavior state logs."""
        now_sec = float(timestamp_sec)
        ts_str = format_timestamp(now_sec)
        added: list[dict[str, Any]] = []

        for track in tracks:
            tid = track.track_id
            state = behaviors.get(tid)
            if state is None:
                continue

            zones = person_zones.get(tid, [])
            dwell_map = active_dwell.get(tid, {})
            if state.loitering_zone and state.loitering_zone in dwell_map:
                primary_zone = state.loitering_zone
                dwell_val = dwell_map[primary_zone]
            elif zones:
                primary_zone = zones[0]
                dwell_val = dwell_map.get(primary_zone, 0.0)
            else:
                primary_zone = "Outside Zones"
                dwell_val = 0.0

            # Always log the moment a person first crosses the loitering threshold
            if state.loitering_triggered:
                added.append(
                    self._append_record(
                        timestamp=ts_str,
                        track_id=tid,
                        zone=state.loitering_zone or primary_zone,
                        action="Loitering",
                        dwell_time_sec=dwell_val,
                        event_category="loitering_alert",
                    )
                )
                if state.action == "Loitering":
                    self._last_behavior_log[tid] = ("Loitering", now_sec)
                    continue

            prev = self._last_behavior_log.get(tid)
            if prev is None:
                should_log = True
            else:
                prev_action, prev_time = prev
                elapsed = now_sec - prev_time
                action_changed = state.action != prev_action
                should_log = (
                    (action_changed and elapsed >= self.transition_debounce_sec)
                    or (elapsed >= self.log_interval_sec)
                )

            if should_log:
                added.append(
                    self._append_record(
                        timestamp=ts_str,
                        track_id=tid,
                        zone=primary_zone,
                        action=state.action,
                        dwell_time_sec=dwell_val,
                        event_category="behavior",
                    )
                )
                self._last_behavior_log[tid] = (state.action, now_sec)

        return added

    def update(
        self,
        tracks: list[TrackedPerson],
        zone_state: dict[str, Any],
        behaviors: dict[int, BehaviorState],
        timestamp_sec: float,
    ) -> list[dict[str, Any]]:
        """Process all zone and behavior events for a single frame."""
        added = self.record_zone_events(zone_state.get("events", []))
        added.extend(
            self.record_behaviors(
                tracks=tracks,
                behaviors=behaviors,
                person_zones=zone_state.get("person_zones", {}),
                active_dwell=zone_state.get("active_dwell", {}),
                timestamp_sec=timestamp_sec,
            )
        )
        return added

    def export_json(self, output_path: str | Path | None = None) -> Path:
        """Write all recorded events to a formatted JSON file."""
        target = Path(output_path) if output_path is not None else self.json_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as file:
            json.dump(self.events, file, indent=2)
        return target

    def export_csv(self, output_path: str | Path | None = None) -> Path:
        """Write all recorded events to a structured CSV file with header row."""
        target = Path(output_path) if output_path is not None else self.csv_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(CSV_FIELDNAMES))
            writer.writeheader()
            for row in self.events:
                writer.writerow(row)
        return target

    def export_all(self) -> tuple[Path, Path]:
        """Export both JSON and CSV event logs and return their paths."""
        return self.export_json(), self.export_csv()


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    zone_analytics = ZoneAnalytics.from_config(cfg)
    behavior = BehaviorAnalyzer.from_config(cfg)
    logger = EventLogger.from_config(cfg)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    frame_skip = 6

    start_frame, end_frame = 2460, 2560
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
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
        _poses, states = behavior.update(
            frame,
            tracks,
            timestamp_sec=video_t,
            active_dwell=zone_state["active_dwell"],
        )
        logger.update(tracks, zone_state, states, timestamp_sec=video_t)

    cap.release()
    closing_events = zone_analytics.finalize(last_t)
    logger.record_zone_events(closing_events)
    json_file, csv_file = logger.export_all()

    print(f"Exported {len(logger.events)} events.")
    print(f"JSON: {json_file}")
    print(f"CSV:  {csv_file}")
    print("First 3 event records:")
    for item in logger.events[:3]:
        print(" ", item)
