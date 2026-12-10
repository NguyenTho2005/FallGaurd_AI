"""Unit tests for the zero-shot cross-dataset evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ai.pose.landmarks import PoseFrame, PoseSample
from ai.preprocessing.pose_preprocessor import PosePreprocessor
from scripts.evaluate_cross_dataset import (
    _policy_label,
    build_windows_for_policy,
    evaluate_windows,
)
from tests.conftest import STANDING, landmark_array


def _sample(raw: list[int], *, group: str, label: int) -> PoseSample:
    frames = [
        PoseFrame(landmarks=landmark_array(STANDING), timestamp=i / 30.0, frame_index=i)
        for i in range(len(raw))
    ]
    return PoseSample(
        frames=frames,
        label=label,
        group_id=group,
        source=group,
        frame_labels=np.zeros(len(raw), dtype=np.int64),
    )


# --------------------------------------------------------------------------- #
# policy labels
# --------------------------------------------------------------------------- #
def test_falling_and_lying_policy_marks_both_states():
    raw = np.array([-1, 0, 1])
    assert _policy_label(raw, is_adl=False, policy="falling_lying").tolist() == [0, 1, 1]


def test_lying_only_policy_excludes_the_transition():
    raw = np.array([-1, 0, 1])
    assert _policy_label(raw, is_adl=False, policy="lying_only").tolist() == [0, 0, 1]


def test_adl_frames_are_negative_under_both_policies():
    raw = np.array([-1, 0, 1])
    for policy in ("falling_lying", "lying_only"):
        assert _policy_label(raw, is_adl=True, policy=policy).tolist() == [0, 0, 0]


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        _policy_label(np.array([-1]), is_adl=False, policy="nope")


# --------------------------------------------------------------------------- #
# windowing
# --------------------------------------------------------------------------- #
def test_windowing_uses_the_policy_and_keeps_alignment(
    settings, preprocessor: PosePreprocessor
):
    fall = _sample([-1, -1, 0, 1, 1, 1, 1, 1], group="urfall_fall_01", label=1)
    adl = _sample([-1, 0, 1, 1, 1, 1, 1, 1], group="urfall_adl_01", label=0)
    metadata = {
        "urfall_fall_01": {"kind": "fall"},
        "urfall_adl_01": {"kind": "adl"},
    }
    raw = {
        "urfall_fall_01": np.array([-1, -1, 0, 1, 1, 1, 1, 1]),
        "urfall_adl_01": np.array([-1, 0, 1, 1, 1, 1, 1, 1]),
    }
    x, y, groups, rows = build_windows_for_policy(
        [fall, adl], raw, metadata, preprocessor,
        sequence_length=4, stride=2, policy="lying_only",
    )
    assert x.shape == (6, 4, preprocessor.feature_dim)
    assert y.tolist() == [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert groups.tolist() == ["urfall_fall_01"] * 3 + ["urfall_adl_01"] * 3
    assert len(rows) == 2
    assert rows[0]["kind"] == "fall"
    assert rows[0]["positive_windows"] == 2


def test_windowing_skips_samples_without_matching_raw_labels(preprocessor):
    fall = _sample([-1, -1, 1, 1], group="urfall_fall_01", label=1)
    x, y, groups, rows = build_windows_for_policy(
        [fall], {}, {"urfall_fall_01": {"kind": "fall"}}, preprocessor,
        sequence_length=4, stride=2, policy="falling_lying",
    )
    assert len(x) == 0
    assert rows == []


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_evaluate_windows_reports_window_and_sequence_metrics():
    y = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.4, 0.2, 0.8])
    groups = np.array(["fall_1", "fall_1", "adl_1", "adl_1"], dtype=object)
    rows = [
        {"group_id": "fall_1", "kind": "fall", "frames": 8, "windows": 2,
         "positive_windows": 2, "positive_frame_rate": 0.5},
        {"group_id": "adl_1", "kind": "adl", "frames": 8, "windows": 2,
         "positive_windows": 0, "positive_frame_rate": 0.0},
    ]
    result = evaluate_windows(y, probabilities, groups, rows, threshold=0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["specificity"] == pytest.approx(0.5)
    assert result["fall_sequences_detected"] == 1
    assert result["fall_sequence_recall"] == pytest.approx(1.0)
    assert result["adl_sequences_false_alarmed"] == 1
    assert result["adl_sequence_false_alarm_rate"] == pytest.approx(1.0)


def test_evaluate_windows_handles_a_single_class_split():
    y = np.zeros(4)
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])
    groups = np.array(["adl_1"] * 4, dtype=object)
    rows = [{"group_id": "adl_1", "kind": "adl", "frames": 4, "windows": 4,
             "positive_windows": 0, "positive_frame_rate": 0.0}]
    result = evaluate_windows(y, probabilities, groups, rows, threshold=0.5)
    assert result["roc_auc"] is None
    assert result["pr_auc"] is None
    assert result["fall_sequences"] == 0
