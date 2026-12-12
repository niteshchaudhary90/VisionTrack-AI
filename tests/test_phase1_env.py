from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_directories_exist():
    """Verify all Phase 1 project directories are present."""
    required_dirs = ["input", "output", "models", "utils", "tests"]
    for dirname in required_dirs:
        dir_path = PROJECT_ROOT / dirname
        assert dir_path.is_dir(), f"Missing required directory: {dir_path}"


def test_core_libraries_import():
    """Verify all required CV, DL, tracking, and YAML libraries import cleanly."""
    import cv2
    import lap
    import numpy as np
    import torch
    import torchvision
    import ultralytics
    from ultralytics.trackers.byte_tracker import BYTETracker

    assert hasattr(cv2, "__version__")
    assert hasattr(np, "__version__")
    assert hasattr(torch, "__version__")
    assert hasattr(torchvision, "__version__")
    assert hasattr(ultralytics, "__version__")
    assert hasattr(lap, "__version__")
    assert BYTETracker is not None


def test_config_yaml_loads_with_required_sections():
    """Verify config.yaml exists and contains expected top-level sections."""
    config_path = PROJECT_ROOT / "config.yaml"
    assert config_path.is_file(), f"Missing config file: {config_path}"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    expected_sections = [
        "video",
        "detection",
        "tracking",
        "zones",
        "behavior",
        "logging",
    ]
    for section in expected_sections:
        assert section in config, f"Missing section '{section}' in config.yaml"
