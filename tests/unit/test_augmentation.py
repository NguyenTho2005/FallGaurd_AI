"""Unit tests for anatomically valid skeleton / temporal augmentation."""

from __future__ import annotations

import numpy as np
import pytest

from ai.config import Settings
from ai.pose.landmarks import POSE_LANDMARK_COUNT, PoseFrame, PoseSample
from ai.training.augmentation import (
    LEFT_RIGHT_PAIRS,
    SWAP_INDICES,
    assert_only_groups,
    augment_sample,
    augment_samples,
    jitter_landmarks,
    mirror_landmarks,
    simulate_dropout,
    speed_scale,
)


def _landmarks(frames: int = 12, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    array = rng.random((frames, POSE_LANDMARK_COUNT, 4)).astype(np.float32)
    array[:, :, 3] = 0.9
    return array


def _sample(frames: int = 12, *, group: str = "train_group", seed: int = 0) -> PoseSample:
    array = _landmarks(frames, seed=seed)
    return PoseSample(
        frames=[
            PoseFrame(landmarks=array[i], timestamp=i / 30.0, frame_index=i)
            for i in range(frames)
        ],
        label=1,
        group_id=group,
        source="test",
        frame_labels=np.array([0] * (frames // 2) + [1] * (frames - frames // 2)),
    )


# --------------------------------------------------------------------------- #
# mirror
# --------------------------------------------------------------------------- #
def test_swap_indices_are_an_involution_and_fix_the_nose():
    assert SWAP_INDICES[0] == 0
    for left, right in LEFT_RIGHT_PAIRS:
        assert SWAP_INDICES[left] == right
        assert SWAP_INDICES[right] == left
    assert np.array_equal(SWAP_INDICES[SWAP_INDICES], np.arange(POSE_LANDMARK_COUNT))


def test_mirror_flips_x_and_swaps_left_right_landmarks():
    array = _landmarks(frames=1)
    mirrored = mirror_landmarks(array)
    # x is mirrored and then follows the swapped landmark ...
    assert np.allclose(mirrored[0, :, 0], 1.0 - array[0, SWAP_INDICES, 0], atol=1e-6)
    # ... and the left/right landmark payloads are swapped.
    for left, right in LEFT_RIGHT_PAIRS:
        assert np.allclose(mirrored[0, left, 1:], array[0, right, 1:], atol=1e-6)
        assert np.allclose(mirrored[0, right, 1:], array[0, left, 1:], atol=1e-6)
    # Nose keeps its y/z/visibility, only x changes.
    assert np.allclose(mirrored[0, 0, 1:], array[0, 0, 1:], atol=1e-6)


def test_mirror_does_not_mutate_the_input():
    array = _landmarks(frames=2)
    original = array.copy()
    mirror_landmarks(array)
    assert np.array_equal(array, original)


def test_mirror_twice_is_the_identity():
    array = _landmarks(frames=3)
    assert np.allclose(mirror_landmarks(mirror_landmarks(array)), array, atol=1e-6)


def test_mirror_rejects_wrong_shape():
    with pytest.raises(ValueError):
        mirror_landmarks(np.zeros((4, 32, 4), dtype=np.float32))


# --------------------------------------------------------------------------- #
# jitter / dropout
# --------------------------------------------------------------------------- #
def test_jitter_is_deterministic_and_leaves_absent_landmarks_alone():
    array = _landmarks(frames=3)
    array[:, 0, :] = 0.0  # landmark 0 absent
    first = jitter_landmarks(array, np.random.default_rng(7), sigma=0.01)
    second = jitter_landmarks(array, np.random.default_rng(7), sigma=0.01)
    assert np.array_equal(first, second)
    assert np.allclose(first[:, 0, :], 0.0)
    assert not np.allclose(first[:, 1:, :3], array[:, 1:, :3])


def test_zero_sigma_jitter_is_a_no_op():
    array = _landmarks(frames=2)
    assert np.array_equal(jitter_landmarks(array, np.random.default_rng(1), sigma=0.0), array)


def test_jitter_keeps_coordinates_in_range():
    array = _landmarks(frames=5)
    output = jitter_landmarks(array, np.random.default_rng(3), sigma=0.05)
    assert output[:, :, 0].min() >= 0.0 and output[:, :, 0].max() <= 1.0
    assert output[:, :, 1].min() >= 0.0 and output[:, :, 1].max() <= 1.0


def test_dropout_zeroes_landmarks_with_zero_visibility():
    array = _landmarks(frames=20)
    saw_a_change = False
    for seed in range(10):
        output = simulate_dropout(
            array, np.random.default_rng(seed), max_frames=5, max_landmarks=8
        )
        if np.array_equal(output, array):
            continue
        saw_a_change = True
        zeroed = np.all(output == 0.0, axis=-1)  # (T, 33)
        assert zeroed.any()
        assert np.all(output[zeroed][:, 3] == 0.0)
    assert saw_a_change


def test_dropout_can_zero_a_contiguous_frame_burst():
    array = _landmarks(frames=20)
    for seed in range(40):
        output = simulate_dropout(
            array, np.random.default_rng(seed), max_frames=5, max_landmarks=8
        )
        zero_rows = np.where(np.all(output == 0.0, axis=(1, 2)))[0]
        if zero_rows.size:
            # The burst is contiguous.
            assert zero_rows.max() - zero_rows.min() + 1 == zero_rows.size
            return
    pytest.fail("no seed produced a full-frame dropout burst")


def test_dropout_is_deterministic():
    array = _landmarks(frames=10)
    first = simulate_dropout(array, np.random.default_rng(11))
    second = simulate_dropout(array, np.random.default_rng(11))
    assert np.array_equal(first, second)


# --------------------------------------------------------------------------- #
# temporal scaling
# --------------------------------------------------------------------------- #
def test_speed_scale_resamples_landmarks_and_labels_together():
    array = _landmarks(frames=30)
    labels = np.array([0] * 20 + [1] * 10, dtype=np.int64)
    scaled, scaled_labels = speed_scale(
        array, labels, np.random.default_rng(5), minimum=0.85, maximum=1.15
    )
    assert scaled.shape[1:] == array.shape[1:]
    assert scaled_labels is not None
    assert scaled_labels.shape[0] == scaled.shape[0]
    assert set(np.unique(scaled_labels)) <= {0, 1}


def test_speed_scale_handles_short_and_label_less_sequences():
    short = _landmarks(frames=1)
    output, labels = speed_scale(short, None, np.random.default_rng(0))
    assert output.shape == short.shape
    assert labels is None


# --------------------------------------------------------------------------- #
# sample-level API
# --------------------------------------------------------------------------- #
def test_augment_sample_preserves_shape_and_labels():
    sample = _sample(frames=16)
    augmented = augment_sample(sample, np.random.default_rng(2), settings=Settings())
    array = augmented.to_array()
    assert array.shape[1:] == (POSE_LANDMARK_COUNT, 4)
    assert augmented.frame_labels is not None
    assert augmented.frame_labels.shape[0] == array.shape[0]
    assert augmented.label == sample.label
    assert augmented.group_id == sample.group_id
    assert augmented.source.endswith("+aug")


def test_augment_samples_is_deterministic_and_keeps_originals():
    samples = [_sample(frames=10, group="g0"), _sample(frames=10, group="g1", seed=1)]
    settings = Settings(augment_copies=2, augment_probability=1.0)
    first = augment_samples(samples, settings=settings, seed=42)
    second = augment_samples(samples, settings=settings, seed=42)
    assert len(first) == len(samples) * (1 + settings.augment_copies)
    assert all(left.group_id == right.group_id for left, right in zip(first, second))
    for left, right in zip(first, second):
        assert np.array_equal(left.to_array(), right.to_array())
    # The first sample of each pair is the untouched original.
    assert np.array_equal(first[0].to_array(), samples[0].to_array())


def test_assert_only_groups_accepts_training_groups():
    assert_only_groups([_sample(group="a"), _sample(group="b")], {"a", "b"})


def test_assert_only_groups_rejects_validation_leakage():
    with pytest.raises(AssertionError, match="augmentation leakage"):
        assert_only_groups([_sample(group="val")], {"train"})
