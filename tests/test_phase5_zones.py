from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import load_config
from zone_analytics import PolygonZone, ZoneAnalytics


def test_polygon_zone_requires_three_vertices():
    """Verify creating a polygon with fewer than 3 points raises ValueError."""
    with pytest.raises(ValueError):
        PolygonZone(name="Invalid", points=np.array([[0, 0], [10, 10]]))


def test_polygon_zone_point_containment():
    """Verify inside, boundary, and outside points are classified accurately."""
    zone = PolygonZone(
        name="Test Square",
        points=np.array([[100, 100], [200, 100], [200, 200], [100, 200]]),
    )
    assert zone.contains_point((150, 150)) is True   # Strictly inside
    assert zone.contains_point((100, 150)) is True   # On boundary
    assert zone.contains_point((50, 150)) is False   # Outside left
    assert zone.contains_point((250, 250)) is False  # Outside bottom-right


def test_config_defines_at_least_two_valid_zones_within_frame():
    """Verify config.yaml loads >= 2 valid polygon zones fitting inside 720x404 video."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    za = ZoneAnalytics.from_config(cfg)

    assert len(za.zones) >= 2
    for z in za.zones:
        assert np.all(z.points[:, 0] >= 0) and np.all(z.points[:, 0] <= 720)
        assert np.all(z.points[:, 1] >= 0) and np.all(z.points[:, 1] <= 404)

    # Known points in Left Aisle (Zone A) and Right Aisle (Zone B)
    assert za.get_zones_for_point((130, 300)) == ["Zone A - Gaming Table"]
    assert za.get_zones_for_point((440, 300)) == ["Zone B - Cashier / Restricted"]
    # Point on center display table between aisles should be in neither zone
    assert za.get_zones_for_point((300, 250)) == []


def test_draw_zones_returns_same_shape_image():
    """Verify draw_zones renders overlays cleanly without altering image shape."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    za = ZoneAnalytics.from_config(cfg)

    cap = cv2.VideoCapture(str(PROJECT_ROOT / cfg["video"]["input_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1960)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    rendered = za.draw_zones(frame)
    assert rendered.shape == frame.shape
    assert not np.array_equal(rendered, frame)


def test_zone_scale_to_frame_adapts_to_new_resolution():
    """Verify polygon zones scale proportionally for arbitrary resolutions like 1920x1080."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    za = ZoneAnalytics.from_config(cfg)
    orig_points = [z.points.copy() for z in za.zones]

    za.scale_to_frame(1440, 808, ref_width=720, ref_height=404)
    for orig, scaled_zone in zip(orig_points, za.zones):
        assert np.array_equal(scaled_zone.points, orig * 2)

    # Restoring back to 720x404 recovers exact original coordinates without rounding drift
    za.scale_to_frame(720, 404, ref_width=720, ref_height=404)
    for orig, restored_zone in zip(orig_points, za.zones):
        assert np.array_equal(restored_zone.points, orig)
