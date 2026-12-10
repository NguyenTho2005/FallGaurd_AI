"""Unit tests for the optional low-light enhancer."""

from __future__ import annotations

import numpy as np
import pytest

from ai.config import Settings
from ai.pose.low_light import LowLightEnhancer, enhance_frame, mean_luminance


def _dark_frame(value: int = 12, shape: tuple[int, int] = (48, 64)) -> np.ndarray:
    return np.full((*shape, 3), value, dtype=np.uint8)


def _bright_frame(value: int = 220, shape: tuple[int, int] = (48, 64)) -> np.ndarray:
    return np.full((*shape, 3), value, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# luminance
# --------------------------------------------------------------------------- #
def test_mean_luminance_of_black_and_white_frames():
    assert mean_luminance(np.zeros((8, 8, 3), dtype=np.uint8)) == pytest.approx(0.0)
    assert mean_luminance(np.full((8, 8, 3), 255, dtype=np.uint8)) == pytest.approx(255.0)


def test_mean_luminance_uses_luma_not_the_channel_mean():
    """A saturated blue frame is darker than its channel mean suggests."""
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:, :, 0] = 255  # blue in BGR
    assert mean_luminance(frame) == pytest.approx(0.114 * 255, rel=1e-4)


def test_mean_luminance_accepts_grayscale():
    assert mean_luminance(np.full((4, 4), 100, dtype=np.uint8)) == pytest.approx(100.0)


def test_mean_luminance_of_an_empty_frame_is_zero():
    assert mean_luminance(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


# --------------------------------------------------------------------------- #
# disabled is a strict no-op
# --------------------------------------------------------------------------- #
def test_disabled_enhancer_returns_the_same_object():
    enhancer = LowLightEnhancer(enabled=False)
    frame = _dark_frame()
    result = enhancer.enhance(frame)
    assert result.frame is frame
    assert result.applied is False
    assert enhancer.frames_seen == 1
    assert enhancer.frames_enhanced == 0


def test_enabled_enhancer_leaves_bright_frames_untouched():
    enhancer = LowLightEnhancer(enabled=True, threshold=60.0)
    frame = _bright_frame()
    result = enhancer.enhance(frame)
    assert result.frame is frame
    assert result.applied is False
    assert result.mean_luminance >= 60.0


# --------------------------------------------------------------------------- #
# dark frames are lifted
# --------------------------------------------------------------------------- #
def test_dark_frame_is_brightened_and_counted():
    enhancer = LowLightEnhancer(enabled=True, threshold=60.0, gamma_max=1.6)
    frame = _dark_frame(10)
    result = enhancer.enhance(frame)
    assert result.applied is True
    assert result.frame is not frame
    assert mean_luminance(result.frame) > mean_luminance(frame)
    assert enhancer.frames_enhanced == 1
    assert enhancer.frames_seen == 1


def test_enhancement_preserves_shape_and_dtype():
    enhancer = LowLightEnhancer(enabled=True)
    frame = _dark_frame(15, shape=(31, 47))
    output = enhancer.enhance(frame).frame
    assert output.shape == frame.shape
    assert output.dtype == np.uint8


def test_status_reports_counters():
    enhancer = LowLightEnhancer(enabled=True)
    enhancer.enhance(_dark_frame())
    enhancer.enhance(_bright_frame())
    status = enhancer.status()
    assert status["enabled"] is True
    assert status["frames_seen"] == 2
    assert status["frames_enhanced"] == 1


def test_enhance_frame_helper_respects_settings(settings: Settings):
    settings.low_light_enhancement = False
    result = enhance_frame(_dark_frame(), settings)
    assert result.applied is False


def test_pose_estimator_creates_the_enhancer_lazily(settings: Settings):
    """Stub instances built with ``__new__`` must still get an enhancer."""
    from ai.pose.pose_estimator import PoseEstimator

    settings.low_light_enhancement = True
    estimator = PoseEstimator.__new__(PoseEstimator)
    estimator._settings = settings
    enhancer = estimator.low_light_enhancer
    assert enhancer.enabled is True
    assert estimator.low_light_enhancer is enhancer
