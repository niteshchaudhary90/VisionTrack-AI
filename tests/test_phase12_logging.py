import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from behavior import BehaviorState
from event_logger import EventLogger, REQUIRED_EVENT_FIELDS
from tests.test_phase10_behavior import _make_track
from zone_analytics import ZoneEvent


def test_event_logger_exports_json_and_csv_with_required_fields(tmp_path):
    """Verify JSON and CSV exports contain all 5 company-mandated event fields cleanly."""
    json_out = tmp_path / "events.json"
    csv_out = tmp_path / "events.csv"
    logger = EventLogger(json_path=json_out, csv_path=csv_out, log_interval_sec=1.0)

    zone_events = [
        ZoneEvent(
            timestamp="00:01:00.00",
            time_sec=60.0,
            track_id=12,
            zone="Zone A - Gaming Table",
            event_type="ENTER",
            dwell_time_sec=0.0,
        )
    ]
    tracks = [_make_track(12, 150, 250)]
    behaviors = {
        12: BehaviorState(
            track_id=12,
            action="Reaching / Hand Raised",
            speed_px_per_sec=3.0,
            is_loitering=True,
            loitering_zone="Zone A - Gaming Table",
            loitering_triggered=True,
        )
    }

    logger.update(
        tracks=tracks,
        zone_state={
            "events": zone_events,
            "person_zones": {12: ["Zone A - Gaming Table"]},
            "active_dwell": {12: {"Zone A - Gaming Table": 18.4}},
        },
        behaviors=behaviors,
        timestamp_sec=74.5,
    )

    exported_json, exported_csv = logger.export_all()
    assert exported_json.is_file()
    assert exported_csv.is_file()

    with open(exported_json, "r", encoding="utf-8") as fj:
        json_rows = json.load(fj)

    assert len(json_rows) == 3  # Zone Enter + Loitering alert + Reaching / Hand Raised
    for row in json_rows:
        for field in REQUIRED_EVENT_FIELDS:
            assert field in row

    reaching_row = json_rows[-1]
    assert reaching_row["timestamp"] == "00:01:14.50"
    assert reaching_row["track_id"] == 12
    assert reaching_row["zone"] == "Zone A - Gaming Table"
    assert reaching_row["action"] == "Reaching / Hand Raised"
    assert reaching_row["dwell_time_sec"] == 18.4

    with open(exported_csv, "r", encoding="utf-8") as fc:
        csv_rows = list(csv.DictReader(fc))

    assert len(csv_rows) == 3
    for field in REQUIRED_EVENT_FIELDS:
        assert field in csv_rows[0]
    assert csv_rows[-1]["timestamp"] == "00:01:14.50"
    assert int(csv_rows[-1]["track_id"]) == 12
    assert float(csv_rows[-1]["dwell_time_sec"]) == 18.4


def test_event_logger_rate_limits_repeated_same_behavior(tmp_path):
    """Verify repeated identical behavior states respect log_interval_sec instead of frame-spamming."""
    logger = EventLogger(
        json_path=tmp_path / "events.json",
        csv_path=tmp_path / "events.csv",
        log_interval_sec=1.0,
        transition_debounce_sec=0.25,
    )
    track = [_make_track(5, 150, 250)]
    state_stand = {5: BehaviorState(track_id=5, action="Standing", speed_px_per_sec=0.0)}
    state_walk = {5: BehaviorState(track_id=5, action="Walking", speed_px_per_sec=40.0)}

    # t=1.0s: initial Standing log (logged)
    logger.record_behaviors(track, state_stand, {}, {}, timestamp_sec=1.0)
    # t=1.3s and t=1.6s: same Standing (< 1.0s interval -> skipped)
    logger.record_behaviors(track, state_stand, {}, {}, timestamp_sec=1.3)
    logger.record_behaviors(track, state_stand, {}, {}, timestamp_sec=1.6)
    # t=2.05s: >= 1.0s since t=1.0s (logged)
    logger.record_behaviors(track, state_stand, {}, {}, timestamp_sec=2.05)
    # t=2.40s: action changed Standing -> Walking after >= 0.25s (logged immediately)
    logger.record_behaviors(track, state_walk, {}, {}, timestamp_sec=2.40)

    assert len(logger.events) == 3
    assert [e["action"] for e in logger.events] == ["Standing", "Standing", "Walking"]


def test_event_logger_empty_export_creates_valid_json_and_csv(tmp_path):
    """Verify exporting with zero events still creates valid empty JSON list and CSV header."""
    logger = EventLogger(
        json_path=tmp_path / "empty.json",
        csv_path=tmp_path / "empty.csv",
    )
    jpath, cpath = logger.export_all()

    with open(jpath, "r", encoding="utf-8") as fj:
        assert json.load(fj) == []

    with open(cpath, "r", encoding="utf-8") as fc:
        rows = list(csv.DictReader(fc))
        assert rows == []
