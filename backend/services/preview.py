"""RAM-only live camera preview.

This module is the **only** place in the backend that touches raw camera pixels. It is
used exclusively by the opt-in ``GET /camera/preview`` endpoint: the service keeps one
latest frame in memory, and this renderer draws the pose skeleton and a status badge onto
a copy, returning JPEG bytes. Nothing here opens a file for writing, and the skeleton API
(``/pose/latest``) never receives pixels.

Keeping the renderer pure (snapshot in, bytes out) makes the alignment easy to test:
landmarks are normalised to the image the pipeline actually saw, so ``x * width`` and
``y * height`` land directly on the user's joints. When ``mirror`` is on, the image is
flipped and the landmark x coordinates become ``1 - x`` before drawing, which keeps the
overlay on the body instead of drifting to the opposite side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ai.pose.landmarks import POSE_CONNECTIONS, POSE_LANDMARK_COUNT

#: Preview is a local calibration aid, not a recording: downsample for ~10 Hz polling.
PREVIEW_MAX_WIDTH = 640
PREVIEW_JPEG_QUALITY = 80
#: Landmarks below this visibility are not drawn; they are usually extrapolated joints.
MIN_LANDMARK_VISIBILITY = 0.3

_GREEN = (153, 211, 52)   # BGR for #34d399
_RED = (113, 113, 248)    # BGR for #f87171
_WHITE = (240, 240, 240)
_MUTED = (184, 163, 148)  # BGR for #94a3b8
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True, slots=True)
class PreviewSnapshot:
    """The single latest frame and everything needed to render it.

    ``frame_bgr`` is a private copy owned by the service; the renderer copies it again
    before drawing, so a preview request can never mutate the frame the pipeline is
    about to use.
    """

    frame_bgr: np.ndarray
    landmarks: list[list[float]] | None
    outcome: dict[str, Any]
    frame_index: int


def _visible_points(
    landmarks: list[list[float]] | None,
    width: int,
    height: int,
    *,
    mirror: bool,
) -> list[tuple[int, int, float] | None]:
    """Map normalised landmarks to pixel coordinates, keeping visibility per point."""
    if not landmarks or len(landmarks) != POSE_LANDMARK_COUNT:
        return [None] * POSE_LANDMARK_COUNT

    points: list[tuple[int, int, float] | None] = []
    for landmark in landmarks:
        if len(landmark) < 4:
            points.append(None)
            continue
        x, y, visibility = float(landmark[0]), float(landmark[1]), float(landmark[3])
        if mirror:
            x = 1.0 - x
        points.append(
            (
                int(round(x * (width - 1))),
                int(round(y * (height - 1))),
                visibility,
            )
        )
    return points


def _draw_skeleton(
    image: np.ndarray,
    landmarks: list[list[float]] | None,
    *,
    mirror: bool,
) -> np.ndarray:
    height, width = image.shape[:2]
    points = _visible_points(landmarks, width, height, mirror=mirror)
    if not any(point is not None for point in points):
        return image

    # Connections first, joints on top: the body reads as one figure rather than dots.
    for start, end in POSE_CONNECTIONS:
        first, second = points[start], points[end]
        if first is None or second is None:
            continue
        if first[2] < MIN_LANDMARK_VISIBILITY or second[2] < MIN_LANDMARK_VISIBILITY:
            continue
        cv2.line(image, first[:2], second[:2], _GREEN, 2, cv2.LINE_AA)

    for index, point in enumerate(points):
        if point is None or point[2] < MIN_LANDMARK_VISIBILITY:
            continue
        center = (point[0], point[1])
        radius = 5 if index == 0 else 3  # nose is the anchor, so make it obvious
        cv2.circle(image, center, radius + 1, (15, 17, 23), -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, _GREEN, -1, cv2.LINE_AA)
    return image


def _draw_hud(image: np.ndarray, snapshot: PreviewSnapshot) -> np.ndarray:
    """Draw a compact top-left badge: status, probability, frame, RAM-only notice."""
    outcome = snapshot.outcome or {}
    prediction = str(outcome.get("prediction", "UNKNOWN")).upper()
    is_fall = prediction == "FALL" or bool(outcome.get("event_confirmed"))
    status = "FALL" if is_fall else "NORMAL"
    status_color = _RED if is_fall else _GREEN
    try:
        probability = float(outcome.get("fall_probability", 0.0))
    except (TypeError, ValueError):
        probability = 0.0

    lines = [
        (status, status_color, 0.62, 2),
        (f"p(fall) {probability:.2f}", _WHITE, 0.46, 1),
        (f"frame #{snapshot.frame_index}", _WHITE, 0.46, 1),
        ("RAM-ONLY PREVIEW - NOT SAVED", _MUTED, 0.40, 1),
    ]

    padding = 9
    line_gap = 5
    sizes = [
        cv2.getTextSize(text, _FONT, scale, thickness)[0] for text, _, scale, thickness in lines
    ]
    box_width = max(size[0] for size in sizes) + padding * 2
    line_heights = [size[1] + line_gap for size in sizes]
    box_height = sum(line_heights) + padding * 2 - line_gap

    height, width = image.shape[:2]
    box_width = min(box_width, width - 2)
    box_height = min(box_height, height - 2)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (box_width, box_height), (15, 17, 23), -1)
    cv2.addWeighted(overlay, 0.62, image, 0.38, 0, image)
    cv2.rectangle(image, (0, 0), (3, box_height), status_color, -1)

    y = padding
    for (text, color, scale, thickness), (text_width, text_height), line_height in zip(
        lines, sizes, line_heights
    ):
        y += text_height
        cv2.putText(
            image, text, (padding, y), _FONT, scale, color, thickness, cv2.LINE_AA
        )
        y += line_gap
    return image


def render_preview_jpeg(
    snapshot: PreviewSnapshot,
    *,
    overlay: bool = True,
    mirror: bool = True,
) -> bytes:
    """Render one JPEG in memory from ``snapshot``.

    Parameters
    ----------
    overlay:
        Draw the 33-joint skeleton on the person. ``False`` returns the bare camera view
        (still with the status badge), which is useful for calibrating the camera.
    mirror:
        Flip horizontally like a mirror. The image and the landmarks are flipped
        together, so the skeleton stays aligned on the body.
    """
    frame = snapshot.frame_bgr
    if frame is None or frame.size == 0:
        raise ValueError("preview frame is empty")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected a BGR frame, got shape {frame.shape}")

    image = frame.copy()
    if mirror:
        image = cv2.flip(image, 1)

    height, width = image.shape[:2]
    if width > PREVIEW_MAX_WIDTH:
        scale = PREVIEW_MAX_WIDTH / float(width)
        image = cv2.resize(
            image,
            (PREVIEW_MAX_WIDTH, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    if overlay:
        image = _draw_skeleton(image, snapshot.landmarks, mirror=mirror)
    image = _draw_hud(image, snapshot)

    ok, buffer = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY]
    )
    if not ok:  # pragma: no cover - OpenCV only fails on invalid input
        raise RuntimeError("could not encode the preview JPEG")
    return buffer.tobytes()
