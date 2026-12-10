"""Unit tests for the RAM-only preview renderer.

The renderer is the only backend code that touches raw pixels, so these tests pin down
the two properties that matter: it returns a valid JPEG without ever touching the disk,
and mirroring flips the image and the landmarks with the same transform so the skeleton
stays on the body.
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.services.preview import (
    PREVIEW_MAX_WIDTH,
    PreviewSnapshot,
    _visible_points,
    render_preview_jpeg,
)
from tests.conftest import STANDING, landmark_array


def _frame(width: int = 320, height: int = 240) -> np.ndarray:
    """A deterministic, non-uniform BGR frame (a flat colour would hide drawing bugs)."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = x[None, :]
    frame[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    frame[:, :, 2] = 90
    return frame


def _snapshot(frame: np.ndarray | None = None) -> PreviewSnapshot:
    return PreviewSnapshot(
        frame_bgr=_frame() if frame is None else frame,
        landmarks=landmark_array(STANDING).astype(float).tolist(),
        outcome={
            "prediction": "NORMAL",
            "fall_probability": 0.07,
            "event_confirmed": False,
        },
        frame_index=42,
    )


def test_render_returns_a_decodable_jpeg_for_every_flag_combination() -> None:
    for overlay in (True, False):
        for mirror in (True, False):
            jpeg = render_preview_jpeg(_snapshot(), overlay=overlay, mirror=mirror)
            assert jpeg.startswith(b"\xff\xd8\xff"), "JPEG SOI marker"
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            assert decoded.shape == (240, 320, 3)


def test_overlay_changes_the_pixels_but_bare_view_does_not_draw_a_skeleton() -> None:
    bare = render_preview_jpeg(_snapshot(), overlay=False, mirror=False)
    drawn = render_preview_jpeg(_snapshot(), overlay=True, mirror=False)
    assert bare != drawn


def test_wide_frames_are_downsampled_for_smooth_browser_updates() -> None:
    snapshot = _snapshot(_frame(width=1280, height=720))
    jpeg = render_preview_jpeg(snapshot)
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[1] == PREVIEW_MAX_WIDTH
    assert decoded.shape[0] < 720


def test_mirror_flips_landmarks_by_the_same_transform_as_the_image() -> None:
    landmarks = landmark_array(STANDING).astype(float).tolist()
    width, height = 320, 240
    plain = _visible_points(landmarks, width, height, mirror=False)
    flipped = _visible_points(landmarks, width, height, mirror=True)
    for first, second in zip(plain, flipped):
        assert first is not None and second is not None
        # x -> width - 1 - x keeps the joint on the mirrored body pixel.
        assert abs(first[0] + second[0] - (width - 1)) <= 1
        assert first[1] == second[1]


def test_renderer_never_writes_a_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    render_preview_jpeg(_snapshot(), overlay=True, mirror=True)
    render_preview_jpeg(_snapshot(), overlay=False, mirror=False)
    assert list(tmp_path.iterdir()) == []


def test_empty_frame_is_rejected_rather_than_encoded() -> None:
    snapshot = PreviewSnapshot(
        frame_bgr=np.zeros((0, 0, 3), dtype=np.uint8),
        landmarks=None,
        outcome={},
        frame_index=0,
    )
    try:
        render_preview_jpeg(snapshot)
    except ValueError as exc:
        assert "empty" in str(exc)
    else:  # pragma: no cover - the raise above is the contract
        raise AssertionError("an empty frame must not be encoded")
