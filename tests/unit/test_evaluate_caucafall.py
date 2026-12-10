"""Unit tests for the CAUCAFall per-subject evaluation report.

No checkpoint, no MediaPipe and no network: the helpers take plain arrays and a
``WindowedDataset``, which is exactly what makes them testable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai.training.dataset import WindowedDataset
from scripts.evaluate_caucafall import (
    DISCLAIMER,
    parse_model_specs,
    per_subject_metrics,
    pick_operating_points,
    render_markdown,
    sweep_thresholds,
)


def _dataset(groups: list[str], labels: list[int], *, sequence_length: int = 4) -> WindowedDataset:
    n = len(labels)
    return WindowedDataset(
        x=np.zeros((n, sequence_length, 145), dtype=np.float32),
        y=np.asarray(labels, dtype=np.float32),
        groups=np.asarray(groups, dtype=object),
        sequence_length=sequence_length,
        feature_dim=145,
        label_names={0: "non_fall", 1: "fall"},
    )


# --------------------------------------------------------------------------- #
# model spec parsing
# --------------------------------------------------------------------------- #
def test_parse_model_specs_reads_name_equals_path(tmp_path: Path):
    path = tmp_path / "model.keras"
    path.write_bytes(b"x")
    specs = parse_model_specs([f"lstm={path}"])
    assert specs == [("lstm", path)]


def test_parse_model_specs_falls_back_to_the_stem(tmp_path: Path):
    path = tmp_path / "caucafall_bilstm.keras"
    path.write_bytes(b"x")
    assert parse_model_specs([str(path)]) == [("caucafall_bilstm", path)]


def test_parse_model_specs_rejects_missing_checkpoint(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        parse_model_specs([f"lstm={tmp_path / 'absent.keras'}"])


def test_parse_model_specs_rejects_malformed_spec(tmp_path: Path):
    with pytest.raises(ValueError):
        parse_model_specs(["=nopath"])


# --------------------------------------------------------------------------- #
# threshold sweeps
# --------------------------------------------------------------------------- #
def test_sweep_thresholds_computes_confusion_and_rates():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.8, 0.6, 0.7, 0.9, 0.95])
    rows = sweep_thresholds(y, probs, thresholds=[0.5, 0.9], dataset_kind="real")
    assert [row["threshold"] for row in rows] == [0.5, 0.9]
    low, high = rows
    # threshold 0.5: everything >= 0.5 is positive -> 4 TP, 1 FP
    assert (low["tp"], low["fp"], low["tn"], low["fn"]) == (4, 1, 3, 0)
    assert low["recall"] == pytest.approx(1.0)
    assert low["specificity"] == pytest.approx(0.75)
    # threshold 0.9: only 0.9 and 0.95 fire -> 2 TP, 0 FP
    assert (high["tp"], high["fp"], high["tn"], high["fn"]) == (2, 0, 4, 2)
    assert high["recall"] == pytest.approx(0.5)
    assert high["false_negative_rate"] == pytest.approx(0.5)
    assert high["specificity"] == pytest.approx(1.0)


def test_pick_operating_points_prefers_f1_then_recall():
    rows = [
        {"threshold": 0.30, "f1": 0.80, "precision": 0.90, "recall": 0.72},
        {"threshold": 0.50, "f1": 0.88, "precision": 0.90, "recall": 0.86},
        {"threshold": 0.70, "f1": 0.88, "precision": 0.95, "recall": 0.82},
    ]
    picks = pick_operating_points(rows, min_recall=0.85)
    # equal F1 -> the higher recall wins, so 0.50
    assert picks["best_f1"]["threshold"] == 0.50
    # only 0.50 meets recall >= 0.85
    assert picks["high_recall"]["threshold"] == 0.50


def test_pick_operating_points_returns_none_when_recall_unreachable():
    rows = [{"threshold": 0.5, "f1": 0.5, "precision": 0.9, "recall": 0.4}]
    picks = pick_operating_points(rows, min_recall=0.9)
    assert picks["best_f1"]["threshold"] == 0.5
    assert picks["high_recall"] is None


# --------------------------------------------------------------------------- #
# per-subject breakdown
# --------------------------------------------------------------------------- #
def test_per_subject_metrics_isolates_each_subject():
    dataset = _dataset(
        ["caucafall_s01"] * 4 + ["caucafall_s02"] * 4,
        [0, 0, 1, 1, 0, 0, 1, 1],
    )
    # s01 is perfect, s02 misses both falls.
    probs = np.array([0.1, 0.2, 0.9, 0.8, 0.1, 0.2, 0.1, 0.2])
    rows = per_subject_metrics(dataset, probs, threshold=0.5, dataset_kind="real")
    by_subject = {row["subject"]: row for row in rows}
    assert set(by_subject) == {"caucafall_s01", "caucafall_s02"}
    assert by_subject["caucafall_s01"]["recall"] == pytest.approx(1.0)
    assert by_subject["caucafall_s01"]["f1"] == pytest.approx(1.0)
    assert by_subject["caucafall_s02"]["recall"] == pytest.approx(0.0)
    assert by_subject["caucafall_s02"]["fn"] == 2
    for row in rows:
        assert row["windows"] == 4
        assert row["fall_windows"] == 2
        assert row["non_fall_windows"] == 2


def test_per_subject_metrics_reports_window_counts_for_single_class_subjects():
    dataset = _dataset(["caucafall_s03"] * 3, [0, 0, 0])
    rows = per_subject_metrics(
        dataset, np.array([0.1, 0.2, 0.3]), threshold=0.5, dataset_kind="real"
    )
    assert len(rows) == 1
    assert rows[0]["non_fall_windows"] == 3
    assert rows[0]["fall_windows"] == 0


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _report_stub() -> dict:
    point = {
        "threshold": 0.8, "accuracy": 0.9, "precision": 0.88, "recall": 0.91,
        "f1": 0.895, "specificity": 0.89, "tp": 10, "fp": 1, "tn": 8, "fn": 1,
    }
    sweep_row = dict(point, threshold=0.8)
    return {
        "dataset": "CAUCAFall",
        "dataset_version": 5,
        "dataset_doi": "10.17632/7w7fccy7ky.5",
        "licence": "CC BY 4.0",
        "dataset_kind": "real",
        "synthetic": False,
        "sequence_length": 30,
        "window_stride": 10,
        "default_threshold": 0.8,
        "split": {
            "train_subjects": 6, "val_subjects": 2, "test_subjects": 2,
            "windows": {"train": 100, "val": 30, "test": 30},
        },
        "results": [
            {
                "name": "lstm",
                "checkpoint": "models/caucafall_lstm.keras",
                "parameters": 56453,
                "latency_ms": {"mean_ms": 1.2, "p50_ms": 1.1, "p95_ms": 1.5},
                "validation_sweep": [sweep_row],
                "test_sweep": [sweep_row],
                "test_operating_points": {"default": dict(point)},
                "test_per_subject": {
                    "default": [
                        {
                            "subject": "caucafall_s01", "windows": 20, "fall_windows": 11,
                            "non_fall_windows": 9, "accuracy": 0.9, "precision": 0.88,
                            "recall": 0.91, "f1": 0.895, "specificity": 0.89,
                            "tp": 10, "fp": 1, "tn": 8, "fn": 1,
                        }
                    ]
                },
            }
        ],
        "notes": ["Operating points come from validation only."],
        "disclaimer": DISCLAIMER,
    }


def test_render_markdown_contains_every_required_section():
    text = render_markdown(_report_stub())
    assert "# CAUCAFall Evaluation" in text
    assert "## Held-out test results" in text
    assert "## Per-subject breakdown" in text
    assert "## Threshold sweeps" in text
    assert "caucafall_s01" in text
    assert "CC BY 4.0" in text
    assert DISCLAIMER in text
    # No SYNTHETIC banner when the data is real.
    assert "SYNTHETIC" not in text


def test_render_markdown_marks_synthetic_data():
    report = _report_stub()
    report["synthetic"] = True
    report["dataset_kind"] = "synthetic"
    text = render_markdown(report)
    assert "SYNTHETIC CAUCAFall Evaluation" in text
    assert "not fall detection" in text


def test_disclaimer_is_the_canonical_non_medical_device_text():
    assert "NOT a medical device" in DISCLAIMER
    assert "human verification" in DISCLAIMER
