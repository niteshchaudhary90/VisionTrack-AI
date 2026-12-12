"""Spatial zone analytics module for virtual polygon zones, entry/exit, dwell time, and trails."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection import PersonDetector
from tracking import PersonTracker, TrackedPerson, _track_color, draw_tracks
from utils.helpers import format_timestamp, load_config


@dataclass
class PolygonZone:
    """Represents a named virtual polygon zone in image coordinates."""

    name: str
    points: np.ndarray
    color: tuple[int, int, int] = (0, 255, 255)

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.int32).reshape(-1, 2)
        if len(pts) < 3:
            raise ValueError(f"Zone '{self.name}' must have at least 3 polygon vertices.")
        self.points = pts

    def contains_point(self, point: tuple[float, float]) -> bool:
        """Return True if (x, y) lies inside or on the boundary of this polygon."""
        result = cv2.pointPolygonTest(self.points, (float(point[0]), float(point[1])), False)
        return result >= 0.0

    @property
    def label_anchor(self) -> tuple[int, int]:
        """Top-left anchor point used to place the zone title cleanly."""
        top_y = int(np.min(self.points[:, 1]))
        left_x = int(np.min(self.points[:, 0]))
        return (left_x, max(22, top_y - 8))


@dataclass
class ZoneEvent:
    """Structured record for a zone ENTER or EXIT event."""

    timestamp: str
    time_sec: float
    track_id: int
    zone: str
    event_type: str
    dwell_time_sec: float = 0.0


class ZoneAnalytics:
    """Manage polygon zones, entry/exit events, cumulative dwell time, and movement trails."""

    def __init__(
        self,
        zones: list[PolygonZone],
        exit_grace_sec: float = 1.5,
        exit_debounce_sec: float = 0.5,
        trajectory_max_len: int = 30,
        trajectory_smooth_alpha: float = 0.55,
    ) -> None:
        if not zones:
            raise ValueError("At least one PolygonZone is required.")
        self.zones = zones
        self._base_points = [z.points.copy() for z in zones]
        self._scaled_dims: tuple[int, int] | None = None
        self.exit_grace_sec = float(exit_grace_sec)
        self.exit_debounce_sec = float(exit_debounce_sec)
        self.trajectory_max_len = max(2, int(trajectory_max_len))
        self.trajectory_smooth_alpha = float(trajectory_smooth_alpha)

        # Active state per Track ID
        self._active_zones: dict[int, set[str]] = {}
        self._last_seen_sec: dict[int, float] = {}
        self._pending_exit_since: dict[tuple[int, str], float] = {}

        # Dwell-time tracking per (track_id, zone_name)
        self._entry_time: dict[tuple[int, str], float] = {}
        self._completed_dwell: dict[tuple[int, str], float] = {}
        self.event_history: list[ZoneEvent] = []

        # Historical smoothed center-point trails per active Track ID
        self._trajectories: dict[int, deque[tuple[int, int]]] = {}
        self._ema_centers: dict[int, tuple[float, float]] = {}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ZoneAnalytics":
        """Build ZoneAnalytics from 'zones' and 'tracking' sections of config.yaml."""
        raw_zones = config.get("zones", [])
        zones: list[PolygonZone] = []
        for item in raw_zones:
            color_list = item.get("color", [0, 255, 255])
            color = (int(color_list[0]), int(color_list[1]), int(color_list[2]))
            zones.append(
                PolygonZone(
                    name=str(item["name"]),
                    points=np.asarray(item["points"], dtype=np.int32),
                    color=color,
                )
            )
        max_len = int(config.get("tracking", {}).get("trajectory_max_len", 30))
        return cls(zones=zones, trajectory_max_len=max_len)

    def get_zones_for_point(self, point: tuple[float, float]) -> list[str]:
        """Return the names of all zones that contain the given (x, y) point."""
        return [zone.name for zone in self.zones if zone.contains_point(point)]

    def scale_to_frame(
        self,
        frame_width: int,
        frame_height: int,
        ref_width: int = 720,
        ref_height: int = 404,
    ) -> None:
        """Proportionally scale polygon zones when a new video has a different resolution."""
        target = (int(frame_width), int(frame_height))
        if self._scaled_dims == target:
            return
        if target == (ref_width, ref_height):
            for zone, base_pts in zip(self.zones, self._base_points):
                zone.points = base_pts.copy()
        else:
            sx = float(frame_width) / float(ref_width)
            sy = float(frame_height) / float(ref_height)
            for zone, base_pts in zip(self.zones, self._base_points):
                scaled = base_pts.astype(np.float32).copy()
                scaled[:, 0] = np.clip(np.round(scaled[:, 0] * sx), 0, frame_width)
                scaled[:, 1] = np.clip(np.round(scaled[:, 1] * sy), 0, frame_height)
                zone.points = scaled.astype(np.int32)
        self._scaled_dims = target

    def get_cumulative_dwell(
        self,
        track_id: int,
        zone_name: str,
        current_time_sec: float | None = None,
    ) -> float:
        """Return cumulative dwell seconds for a Track ID in a specific zone."""
        key = (track_id, zone_name)
        total = self._completed_dwell.get(key, 0.0)
        if key in self._entry_time and current_time_sec is not None:
            total += max(0.0, float(current_time_sec) - self._entry_time[key])
        return round(total, 2)

    def get_dwell_summary(
        self,
        current_time_sec: float | None = None,
    ) -> dict[int, dict[str, float]]:
        """Return cumulative dwell seconds grouped as {track_id: {zone_name: seconds}}."""
        all_keys = set(self._completed_dwell.keys()) | set(self._entry_time.keys())
        summary: dict[int, dict[str, float]] = {}
        for tid, zone_name in sorted(all_keys):
            dwell_val = self.get_cumulative_dwell(tid, zone_name, current_time_sec)
            summary.setdefault(tid, {})[zone_name] = dwell_val
        return summary

    def _update_trajectory(self, track_id: int, center: tuple[int, int]) -> list[tuple[int, int]]:
        """Update EMA-smoothed center-point trail for a tracked person."""
        cx, cy = float(center[0]), float(center[1])
        if track_id not in self._ema_centers:
            sx, sy = cx, cy
        else:
            prev_x, prev_y = self._ema_centers[track_id]
            a = self.trajectory_smooth_alpha
            sx = a * cx + (1.0 - a) * prev_x
            sy = a * cy + (1.0 - a) * prev_y

        self._ema_centers[track_id] = (sx, sy)
        if track_id not in self._trajectories:
            self._trajectories[track_id] = deque(maxlen=self.trajectory_max_len)
        self._trajectories[track_id].append((int(round(sx)), int(round(sy))))
        return list(self._trajectories[track_id])

    def _emit_event(
        self,
        frame_events: list[ZoneEvent],
        time_sec: float,
        track_id: int,
        zone_name: str,
        event_type: str,
        dwell_time_sec: float,
    ) -> None:
        """Create and record a ZoneEvent."""
        ev = ZoneEvent(
            timestamp=format_timestamp(time_sec),
            time_sec=round(time_sec, 2),
            track_id=track_id,
            zone=zone_name,
            event_type=event_type,
            dwell_time_sec=round(dwell_time_sec, 2),
        )
        frame_events.append(ev)
        self.event_history.append(ev)

    def _open_zone_visit(
        self,
        frame_events: list[ZoneEvent],
        time_sec: float,
        track_id: int,
        zone_name: str,
    ) -> None:
        """Record zone entry timestamp and emit ENTER event."""
        key = (track_id, zone_name)
        self._entry_time[key] = time_sec
        prior_dwell = self._completed_dwell.get(key, 0.0)
        self._emit_event(frame_events, time_sec, track_id, zone_name, "ENTER", prior_dwell)

    def _close_zone_visit(
        self,
        frame_events: list[ZoneEvent],
        exit_time_sec: float,
        track_id: int,
        zone_name: str,
    ) -> None:
        """Accumulate elapsed visit dwell time and emit EXIT event."""
        key = (track_id, zone_name)
        entry_t = self._entry_time.pop(key, exit_time_sec)
        visit_duration = max(0.0, exit_time_sec - entry_t)
        cumulative = self._completed_dwell.get(key, 0.0) + visit_duration
        self._completed_dwell[key] = cumulative
        self._emit_event(frame_events, exit_time_sec, track_id, zone_name, "EXIT", cumulative)

    def update(
        self,
        tracks: list[TrackedPerson],
        timestamp_sec: float,
    ) -> dict[str, Any]:
        """Update zone occupancy, dwell timers, events, and center-point trajectory trails."""
        now_sec = float(timestamp_sec)
        frame_events: list[ZoneEvent] = []
        person_zones: dict[int, list[str]] = {}
        active_dwell: dict[int, dict[str, float]] = {}
        trajectories: dict[int, list[tuple[int, int]]] = {}
        seen_ids: set[int] = set()

        for track in tracks:
            tid = track.track_id
            seen_ids.add(tid)
            self._last_seen_sec[tid] = now_sec
            trajectories[tid] = self._update_trajectory(tid, track.center)

            curr_zones = set(self.get_zones_for_point(track.foot_point))
            prev_zones = set(self._active_zones.get(tid, set()))

            for zone_name in curr_zones:
                self._pending_exit_since.pop((tid, zone_name), None)

            for zone_name in sorted(curr_zones - prev_zones):
                self._open_zone_visit(frame_events, now_sec, tid, zone_name)
                prev_zones.add(zone_name)

            for zone_name in sorted(prev_zones - curr_zones):
                key = (tid, zone_name)
                if key not in self._pending_exit_since:
                    self._pending_exit_since[key] = now_sec
                outside_duration = now_sec - self._pending_exit_since[key]
                if outside_duration >= self.exit_debounce_sec:
                    exit_time = self._pending_exit_since.pop(key)
                    self._close_zone_visit(frame_events, exit_time, tid, zone_name)
                    prev_zones.discard(zone_name)

            self._active_zones[tid] = prev_zones
            sorted_zones = sorted(prev_zones)
            person_zones[tid] = sorted_zones
            active_dwell[tid] = {
                zname: self.get_cumulative_dwell(tid, zname, now_sec)
                for zname in sorted_zones
            }

        stale_ids = [
            tid
            for tid in list(self._last_seen_sec.keys())
            if tid not in seen_ids and (now_sec - self._last_seen_sec.get(tid, now_sec)) > self.exit_grace_sec
        ]
        for tid in stale_ids:
            last_t = self._last_seen_sec.get(tid, now_sec)
            for zone_name in sorted(self._active_zones.get(tid, set())):
                self._pending_exit_since.pop((tid, zone_name), None)
                self._close_zone_visit(frame_events, last_t, tid, zone_name)
            self._active_zones.pop(tid, None)
            self._last_seen_sec.pop(tid, None)
            self._trajectories.pop(tid, None)
            self._ema_centers.pop(tid, None)

        zone_counts = {
            zone.name: sum(1 for zlist in person_zones.values() if zone.name in zlist)
            for zone in self.zones
        }

        return {
            "events": frame_events,
            "person_zones": person_zones,
            "zone_counts": zone_counts,
            "active_dwell": active_dwell,
            "trajectories": trajectories,
        }

    def finalize(self, timestamp_sec: float) -> list[ZoneEvent]:
        """Close any still-open zone occupancies when video processing ends."""
        closing_events: list[ZoneEvent] = []
        for tid in sorted(list(self._active_zones.keys())):
            close_t = self._last_seen_sec.get(tid, float(timestamp_sec))
            for zone_name in sorted(self._active_zones[tid]):
                self._pending_exit_since.pop((tid, zone_name), None)
                self._close_zone_visit(closing_events, close_t, tid, zone_name)
        self._active_zones.clear()
        self._last_seen_sec.clear()
        self._trajectories.clear()
        self._ema_centers.clear()
        return closing_events

    def draw_zones(
        self,
        frame: np.ndarray,
        alpha: float = 0.20,
        zone_counts: dict[str, int] | None = None,
    ) -> np.ndarray:
        """Draw translucent polygon fills, outlines, and optional live occupancy counts."""
        annotated = frame.copy()
        overlay = frame.copy()

        for zone in self.zones:
            cv2.fillPoly(overlay, [zone.points], zone.color)

        cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0.0, dst=annotated)

        for zone in self.zones:
            cv2.polylines(annotated, [zone.points], isClosed=True, color=zone.color, thickness=2)
            ax, ay = zone.label_anchor
            label = zone.name
            if zone_counts is not None and zone.name in zone_counts:
                label = f"{zone.name} | Count: {zone_counts[zone.name]}"
            cv2.putText(
                annotated,
                label,
                (ax, ay),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                zone.color,
                2,
                cv2.LINE_AA,
            )

        return annotated


def draw_dwell_labels(
    frame: np.ndarray,
    tracks: list[TrackedPerson],
    active_dwell: dict[int, dict[str, float]],
) -> np.ndarray:
    """Draw live per-person zone dwell timers underneath bounding boxes."""
    annotated = frame.copy()
    for track in tracks:
        dwell_map = active_dwell.get(track.track_id, {})
        if not dwell_map:
            continue
        x1, _y1, _x2, y2 = [int(round(v)) for v in track.bbox]
        max_dwell = max(dwell_map.values())
        text = f"Dwell: {max_dwell:.1f}s"
        cv2.putText(
            annotated,
            text,
            (x1, min(annotated.shape[0] - 8, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def draw_trajectories(
    frame: np.ndarray,
    tracks: list[TrackedPerson],
    trajectories: dict[int, list[tuple[int, int]]],
) -> np.ndarray:
    """Draw smooth tapered historical center-point trails for active tracks."""
    annotated = frame.copy()
    for track in tracks:
        pts = trajectories.get(track.track_id, [])
        if len(pts) < 2:
            continue
        color = _track_color(track.track_id)
        total = len(pts)
        for i in range(1, total):
            thickness = 1 if i < total * 0.4 else (2 if i < total * 0.8 else 3)
            cv2.line(annotated, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
    return annotated


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    detector = PersonDetector.from_config(cfg)
    tracker = PersonTracker.from_config(cfg)
    zone_analytics = ZoneAnalytics.from_config(cfg)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 59.94
    frame_skip = int(cfg["video"].get("frame_skip", 3))

    start_frame, end_frame = 900, 1450
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    preview_saved = False
    last_time = start_frame / fps
    for frame_idx in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (frame_idx - start_frame) % frame_skip != 0:
            continue

        video_t = frame_idx / fps
        last_time = video_t
        det = detector.detect(frame, conf_threshold=tracker.track_low_thresh)
        tracks = tracker.update(det, frame=frame)
        zone_state = zone_analytics.update(tracks, timestamp_sec=video_t)

        if frame_idx >= 1370 and not preview_saved and len(tracks) >= 3:
            vis = zone_analytics.draw_zones(frame, zone_counts=zone_state["zone_counts"])
            vis = draw_trajectories(vis, tracks, zone_state["trajectories"])
            vis = draw_tracks(vis, tracks)
            vis = draw_dwell_labels(vis, tracks, zone_state["active_dwell"])
            out_path = Path("output/phase8_trajectory_preview.jpg")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), vis)
            preview_saved = True
            print(
                f"Saved trajectory preview at frame {frame_idx} with trail lengths:",
                {tid: len(pts) for tid, pts in zone_state["trajectories"].items()},
            )

    cap.release()
    zone_analytics.finalize(last_time)
