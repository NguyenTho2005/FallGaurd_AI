"""Unit tests for the low-light train/serve parity helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ai.pose.landmarks import PoseFrame, PoseSample
from scripts.check_lowlight_parity import feature_shift, filter_subject, render_markdown


def _sample(group: str) -> PoseSample:
    return PoseSample(
        frames=[PoseFrame(landmarks=np.zeros((33, 4), dtype=np.float32), timestamp=0.0)],
        label=0,
        group_id=group,
        source=group,
    )


# --------------------------------------------------------------------------- #
# subject filtering
# --------------------------------------------------------------------------- #
def test_filter_subject_keeps_only_the_requested_group():
    samples = [_sample("caucafall_s06"), _sample("caucafall_s07"), _sample("caucafall_s06")]
    kept = filter_subject(samples, "caucafall_s06")
    assert len(kept) == 2
    assert all(sample.group_id == "caucafall_s06" for sample in kept)


def test_filter_subject_returns_empty_for_an_absent_group():
    assert filter_subject([_sample("a")], "missing") == []


# --------------------------------------------------------------------------- #
# feature shift
# --------------------------------------------------------------------------- #
def test_feature_shift_of_identical_tensors_is_zero():
    x = np.ones((3, 4, 5), dtype=np.float32)
    shift = feature_shift(x, x.copy())
    assert shift["windows"] == 3
    assert shift["mean_abs_delta"] == pytest.approx(0.0)
    assert shift["identical"] == 3


def test_feature_shift_ignores_all_zero_windows():
    original = np.zeros((2, 4, 5), dtype=np.float32)
    enhanced = np.zeros((2, 4, 5), dtype=np.float32)
    original[1] = 1.0
    enhanced[1] = 1.5
    shift = feature_shift(original, enhanced)
    # Only the informative window is compared, so the mean delta is 0.5, not 0.25.
    assert shift["windows"] == 1
    assert shift["mean_abs_delta"] == pytest.approx(0.5)
    assert shift["max_abs_delta"] == pytest.approx(0.5)


def test_feature_shift_reports_the_number_of_unchanged_windows():
    original = np.ones((4, 2, 2), dtype=np.float32)
    enhanced = original.copy()
    enhanced[0] = 2.0
    shift = feature_shift(original, enhanced)
    assert shift["identical"] == 3


def test_feature_shift_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        feature_shift(np.zeros((2, 3, 4), np.float32), np.zeros((3, 3, 4), np.float32))


def test_feature_shift_of_all_zero_tensors_reports_no_windows():
    zeros = np.zeros((2, 3, 4), dtype=np.float32)
    shift = feature_shift(zeros, zeros.copy())
    assert shift["windows"] == 0
    assert shift["mean_abs_delta"] == 0.0


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _row(recall: float, precision: float, f1: float) -> dict:
    return {
        "threshold": 0.4,
        "accuracy": 0.9,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [[10, 1], [2, 7]],
        "n_windows": 20,
        "mean_probability": 0.5,
        "positive_windows": 9,
    }


def test_render_markdown_includes_both_conditions_and_the_verdict():
    report = {
        "subject": "caucafall_s06",
        "fold": 1,
        "checkpoint": "models/cv_caucafall/fold1_baseline_lstm.keras",
        "threshold": 0.4,
        "conditions": {
            "original landmarks": _row(0.50, 0.80, 0.6154),
            "enhanced landmarks": _row(0.70, 0.75, 0.7241),
        },
        "delta": {"accuracy": 0.0, "precision": -0.05, "recall": 0.2, "f1": 0.1087,
                  "mean_probability": 0.03},
        "shift": {"windows": 18, "mean_abs_delta": 0.012, "max_abs_delta": 0.4,
                  "identical": 2},
        "verdict": "Retrain on enhanced landmarks.",
    }
    markdown = render_markdown(report)
    assert "train/serve parity" in markdown
    assert "original landmarks" in markdown
    assert "enhanced landmarks" in markdown
    assert "+0.2000" in markdown
    assert "Retrain on enhanced landmarks." in markdown
