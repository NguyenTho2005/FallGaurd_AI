"""Optional adaptive low-light enhancement, applied before pose estimation.

Why this exists
---------------
CAUCAFall's two 0-lux recordings lose 25-43 % of their frames to MediaPipe pose
dropout (``docs/DATASET_PIPELINE.md`` §5.3). A *lightweight* pre-processing step can
recover contrast without changing the model or the feature contract:

1. measure the frame's mean luminance on the grayscale plane;
2. if it is below :attr:`Settings.low_light_threshold`, apply CLAHE on the LAB ``L``
   channel and an adaptive gamma lift;
3. otherwise return the frame **unchanged** (no copy, no cost beyond the measurement).

Train/serve parity
------------------
This module is called from :class:`ai.pose.pose_estimator.PoseEstimator`, which is the
same class used by offline ingestion (``scripts/prepare_caucafall.py``) and live
inference. Enabling it therefore changes both paths identically; it never lives in a
training-only script.

The default is **on** (``FALLGUARD_LOW_LIGHT_ENHANCEMENT=true``, threshold 85). The A/B on
CAUCAFall's 0-lux subjects recovered +13.1 pp pose detection on dark fall clips with no
change on the well-lit control; the measured evidence is in
``IMPLEMENTATION_STATUS.md`` and ``reports/lowlight_ab_t85.md``. Set the flag to ``false``
to restore the pre-enhancement path exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai.config import Settings, get_settings
from ai.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class LowLightResult:
    """Outcome of one enhancement decision."""

    frame: np.ndarray
    mean_luminance: float
    applied: bool


def mean_luminance(frame: np.ndarray) -> float:
    """Mean luminance of a BGR (or grayscale) frame on the 0-255 scale.

    Uses the Rec. 601 luma weights rather than a plain channel mean: on a dark red or
    blue scene the channel mean overstates brightness, which would skip enhancement
    exactly when it is needed.
    """
    array = np.asarray(frame)
    if array.size == 0:
        return 0.0
    if array.ndim == 2:
        gray = array.astype(np.float32)
    elif array.ndim == 3 and array.shape[2] >= 3:
        bgr = array[:, :, :3].astype(np.float32)
        gray = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
    else:
        return 0.0
    return float(np.clip(gray.mean(), 0.0, 255.0))


class LowLightEnhancer:
    """LAB-CLAHE + adaptive gamma, gated on measured luminance.

    Parameters
    ----------
    settings:
        Configuration; defaults to the process-wide singleton.
    enabled / threshold / clip_limit / gamma_max:
        Optional overrides, used by the A/B benchmark and tests. When omitted the
        corresponding :class:`Settings` value applies.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        enabled: bool | None = None,
        threshold: float | None = None,
        clip_limit: float | None = None,
        gamma_max: float | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.enabled = bool(settings.low_light_enhancement if enabled is None else enabled)
        self.threshold = float(settings.low_light_threshold if threshold is None else threshold)
        self.clip_limit = float(settings.low_light_clip_limit if clip_limit is None else clip_limit)
        self.gamma_max = float(settings.low_light_gamma_max if gamma_max is None else gamma_max)
        self.frames_seen = 0
        self.frames_enhanced = 0
        self._clahe = None
        if self.enabled:
            try:
                import cv2

                self._cv2 = cv2
                self._clahe = cv2.createCLAHE(
                    clipLimit=max(0.0, self.clip_limit), tileGridSize=(8, 8)
                )
            except Exception:  # pragma: no cover - cv2 is a hard dependency
                logger.warning(
                    "OpenCV is unavailable; low-light enhancement is disabled", exc_info=True
                )
                self.enabled = False

    # ------------------------------------------------------------------ #
    # enhancement
    # ------------------------------------------------------------------ #
    def enhance(self, frame: np.ndarray) -> LowLightResult:
        """Return an enhanced frame when the frame is dark, else the input itself."""
        array = np.asarray(frame)
        luminance = mean_luminance(array)
        self.frames_seen += 1
        if not self.enabled or self._clahe is None or array.size == 0:
            return LowLightResult(array, luminance, False)
        if luminance >= self.threshold:
            return LowLightResult(array, luminance, False)

        try:
            output = self._enhance_dark(array, luminance)
        except Exception:  # pragma: no cover - defensive, never break inference
            logger.warning("Low-light enhancement failed; using the original frame", exc_info=True)
            return LowLightResult(array, luminance, False)
        self.frames_enhanced += 1
        return LowLightResult(output, luminance, True)

    def _enhance_dark(self, array: np.ndarray, luminance: float) -> np.ndarray:
        cv2 = self._cv2
        source = array
        if source.ndim == 2:
            source = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if source.ndim != 3 or source.shape[2] < 3:
            return array
        source = source[:, :, :3]
        if source.dtype != np.uint8:
            source = np.clip(source, 0, 255).astype(np.uint8)

        # 1) CLAHE on the LAB lightness channel: local contrast without clipping colour.
        lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        lightness = self._clahe.apply(lightness)
        merged = cv2.merge([lightness, a_channel, b_channel])
        contrast = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        # 2) Adaptive gamma: darker frames get a stronger lift, bounded by gamma_max.
        darkness = 1.0 - min(1.0, max(0.0, luminance / max(self.threshold, 1e-6)))
        gamma = 1.0 + (self.gamma_max - 1.0) * darkness
        if gamma <= 1.0 + 1e-6:
            return contrast
        lookup = ((np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / gamma)) * 255.0
        return cv2.LUT(contrast, np.clip(lookup, 0, 255).astype(np.uint8))

    def status(self) -> dict[str, object]:
        return {
            "enabled": bool(self.enabled),
            "threshold": self.threshold,
            "clip_limit": self.clip_limit,
            "gamma_max": self.gamma_max,
            "frames_seen": self.frames_seen,
            "frames_enhanced": self.frames_enhanced,
        }


def enhance_frame(frame: np.ndarray, settings: Settings | None = None) -> LowLightResult:
    """Convenience one-shot helper (used by the A/B benchmark and tests)."""
    return LowLightEnhancer(settings).enhance(frame)


__all__ = ["LowLightEnhancer", "LowLightResult", "enhance_frame", "mean_luminance"]
