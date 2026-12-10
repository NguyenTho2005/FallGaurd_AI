"""Anatomically valid skeleton and temporal augmentation.

Design rules
------------
* Augmentation operates on **raw** ``(T, 33, 4)`` landmarks, *before*
  :class:`~ai.preprocessing.pose_preprocessor.PosePreprocessor`. Normalised
  coordinates, torso angles and kinematic descriptors are therefore recomputed from
  the augmented pose, so the physics stays consistent.
* It is applied **only to the training groups**, after the group-disjoint split. The
  validation and test splits are never touched -- ``train_model`` calls this module
  with the training group ids and asserts the result cannot contain another group.
* Every operation is deterministic given a seed, so a run is reproducible.

Operations
----------
``mirror``
    Horizontal flip: ``x -> 1 - x`` **and** swap every left/right MediaPipe index
    pair. Mirroring without swapping would turn a left fall into a right fall and teach
    the model a false anatomy.
``jitter``
    Small Gaussian noise on visible coordinates (normalised units), clipped to the
    valid range. Teaches tolerance to detector noise.
``dropout``
    A short burst of zeroed frames or a random landmark subset, with
    ``visibility = 0`` preserved. Mirrors the real dark-room / occlusion failures.
``speed``
    Mild temporal resampling (0.85x-1.15x) with the per-frame label timeline resampled
    alongside it. Bridges the 23 FPS CAUCAFall / 30 FPS webcam / UR Fall shift.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from ai.config import Settings, get_settings
from ai.logging_config import get_logger
from ai.pose.landmarks import POSE_LANDMARK_COUNT, POSE_LANDMARK_WIDTH, PoseFrame, PoseSample

logger = get_logger(__name__)

#: MediaPipe left/right landmark pairs (facial + upper limb + lower limb + feet).
LEFT_RIGHT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4),    # eye inner
    (2, 5),    # eye centre
    (3, 6),    # eye outer
    (7, 8),    # ears
    (9, 10),   # mouth corners
    (11, 12),  # shoulders
    (13, 14),  # elbows
    (15, 16),  # wrists
    (17, 18),  # pinkies
    (19, 20),  # index fingers
    (21, 22),  # thumbs
    (23, 24),  # hips
    (25, 26),  # knees
    (27, 28),  # ankles
    (29, 30),  # heels
    (31, 32),  # foot indices
)

#: Index permutation that swaps left and right landmarks. ``NOSE`` (0) is a fixed point.
SWAP_INDICES: np.ndarray = np.arange(POSE_LANDMARK_COUNT, dtype=np.int64)
for _left, _right in LEFT_RIGHT_PAIRS:
    SWAP_INDICES[_left] = _right
    SWAP_INDICES[_right] = _left

#: Visibility below which a landmark is treated as absent by the augmentation code.
VISIBLE_THRESHOLD = 0.05


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def _as_sequence(array: np.ndarray, *, name: str = "landmarks") -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (POSE_LANDMARK_COUNT, POSE_LANDMARK_WIDTH):
        raise ValueError(
            f"{name} must have shape (T, {POSE_LANDMARK_COUNT}, {POSE_LANDMARK_WIDTH}), "
            f"got {values.shape}"
        )
    return values


# --------------------------------------------------------------------------- #
# operations
# --------------------------------------------------------------------------- #
def mirror_landmarks(array: np.ndarray) -> np.ndarray:
    """Anatomically correct horizontal flip of a landmark sequence.

    ``x -> 1 - x`` and every left/right index pair is swapped. ``z`` (relative depth)
    and ``visibility`` follow their landmark.
    """
    values = _as_sequence(array).copy()
    values[:, :, 0] = 1.0 - values[:, :, 0]
    values[:, :, 0] = np.clip(values[:, :, 0], 0.0, 1.0)
    return values[:, SWAP_INDICES, :]


def jitter_landmarks(
    array: np.ndarray, rng: np.random.Generator, *, sigma: float = 0.01
) -> np.ndarray:
    """Add small Gaussian noise to visible coordinates; absent landmarks stay zero."""
    values = _as_sequence(array).copy()
    if sigma <= 0.0:
        return values
    visible = values[:, :, 3] > VISIBLE_THRESHOLD
    noise = rng.normal(0.0, float(sigma), size=values[:, :, :3].shape).astype(np.float32)
    # Only perturb visible landmarks, and only their coordinates (not visibility).
    values[:, :, :3] = np.where(visible[:, :, None], values[:, :, :3] + noise, values[:, :, :3])
    values[:, :, 0] = np.clip(values[:, :, 0], 0.0, 1.0)
    values[:, :, 1] = np.clip(values[:, :, 1], 0.0, 1.0)
    values[:, :, 2] = np.clip(values[:, :, 2], -2.0, 2.0)
    return values


def simulate_dropout(
    array: np.ndarray,
    rng: np.random.Generator,
    *,
    max_frames: int = 5,
    max_landmarks: int = 8,
) -> np.ndarray:
    """Simulate a pose dropout: a frame burst or a partial-occlusion landmark subset.

    Zeroed entries carry ``visibility = 0``, exactly like a real undetected pose, so the
    presence flag and the density gate see the gap.
    """
    values = _as_sequence(array).copy()
    total_frames = values.shape[0]
    if total_frames == 0:
        return values

    if rng.random() < 0.5:
        # Contiguous frame burst: the camera lost the person for a moment.
        length = int(rng.integers(1, max(2, min(max_frames, total_frames) + 1)))
        start = int(rng.integers(0, max(1, total_frames - length + 1)))
        values[start:start + length, :, :] = 0.0
        return values

    # Partial occlusion: a random subset of landmarks is absent in a frame segment.
    count = int(rng.integers(1, max(2, min(max_landmarks, POSE_LANDMARK_COUNT) + 1)))
    indices = rng.choice(POSE_LANDMARK_COUNT, size=count, replace=False)
    length = int(rng.integers(1, max(2, min(max_frames, total_frames) + 1)))
    start = int(rng.integers(0, max(1, total_frames - length + 1)))
    values[start:start + length, indices, :] = 0.0
    return values


def speed_scale(
    array: np.ndarray,
    frame_labels: np.ndarray | None,
    rng: np.random.Generator,
    *,
    minimum: float = 0.85,
    maximum: float = 1.15,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resample a sequence in time by a factor in ``[minimum, maximum]``.

    ``factor > 1`` plays the clip faster (fewer frames), ``factor < 1`` slower (more
    frames). Landmarks are linearly interpolated; per-frame labels take the nearest
    source frame, so the fall/non-fall timeline stays aligned.
    """
    values = _as_sequence(array)
    total = values.shape[0]
    if total < 2 or maximum <= minimum:
        labels = None if frame_labels is None else np.asarray(frame_labels, dtype=np.int64).copy()
        return values.copy(), labels
    factor = float(rng.uniform(minimum, maximum))
    new_total = max(2, int(round(total / factor)))
    if new_total == total:
        labels = None if frame_labels is None else np.asarray(frame_labels, dtype=np.int64).copy()
        return values.copy(), labels

    positions = np.linspace(0.0, total - 1.0, new_total, dtype=np.float32)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, total - 1)
    weight = (positions - lower)[:, None, None]
    resampled = values[lower] * (1.0 - weight) + values[upper] * weight
    resampled = np.clip(resampled, 0.0, 1.0).astype(np.float32)

    labels: np.ndarray | None = None
    if frame_labels is not None:
        source = np.asarray(frame_labels, dtype=np.int64).reshape(-1)
        if source.shape[0] == total:
            labels = source[np.rint(positions).astype(np.int64)]
    return resampled, labels


# --------------------------------------------------------------------------- #
# sample-level augmentation
# --------------------------------------------------------------------------- #
def augment_sample(
    sample: PoseSample,
    rng: np.random.Generator,
    *,
    settings: Settings,
    probability: float | None = None,
) -> PoseSample:
    """Return one augmented copy of ``sample`` (the original is not modified)."""
    probability = float(settings.augment_probability if probability is None else probability)
    array = sample.to_array()
    labels = None if sample.frame_labels is None else np.asarray(sample.frame_labels).copy()

    if rng.random() < probability:
        array = mirror_landmarks(array)
    if rng.random() < probability:
        array = jitter_landmarks(array, rng, sigma=settings.augment_jitter_std)
    if rng.random() < settings.augment_dropout_probability:
        array = simulate_dropout(
            array,
            rng,
            max_frames=settings.augment_dropout_max_frames,
            max_landmarks=settings.augment_dropout_max_landmarks,
        )
    if rng.random() < probability:
        array, labels = speed_scale(
            array,
            labels,
            rng,
            minimum=settings.augment_speed_min,
            maximum=settings.augment_speed_max,
        )

    frames = [
        PoseFrame(
            landmarks=array[index].astype(np.float32),
            timestamp=float(index) / 30.0,
            frame_index=index,
        )
        for index in range(array.shape[0])
    ]
    return PoseSample(
        frames=frames,
        label=int(sample.label),
        group_id=sample.group_id,
        source=f"{sample.source}+aug",
        frame_labels=labels,
    )


def augment_samples(
    samples: Sequence[PoseSample],
    *,
    settings: Settings | None = None,
    seed: int | None = None,
    copies: int | None = None,
) -> list[PoseSample]:
    """Return the original samples plus ``copies`` augmented variants of each.

    The result is deterministic for a given ``(seed, samples)``. Only pass the **training**
    samples here; the function does not know about splits and cannot enforce that on its
    own, which is why :func:`ai.training.trainer.train_model` selects the groups first.
    """
    settings = settings or get_settings()
    copies = int(settings.augment_copies if copies is None else copies)
    if copies < 1:
        return list(samples)
    rng = np.random.default_rng(settings.random_seed if seed is None else int(seed))
    augmented: list[PoseSample] = []
    for sample in samples:
        augmented.append(sample)
        for _ in range(copies):
            augmented.append(augment_sample(sample, rng, settings=settings))
    logger.info(
        "Augmented %d training sample(s) into %d (%d copy/copies each)",
        len(samples), len(augmented), copies,
    )
    return augmented


def assert_only_groups(samples: Iterable[PoseSample], allowed_groups: Iterable[str]) -> None:
    """Raise if any sample belongs to a group outside ``allowed_groups``."""
    allowed = {str(group) for group in allowed_groups}
    for sample in samples:
        if str(sample.group_id) not in allowed:
            raise AssertionError(
                f"augmentation leakage: sample group '{sample.group_id}' is not in the "
                "training group set"
            )


__all__ = [
    "LEFT_RIGHT_PAIRS",
    "SWAP_INDICES",
    "assert_only_groups",
    "augment_sample",
    "augment_samples",
    "jitter_landmarks",
    "mirror_landmarks",
    "simulate_dropout",
    "speed_scale",
]
