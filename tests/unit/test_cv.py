"""Unit tests for deterministic Leave-2-Subjects-Out folds."""

from __future__ import annotations

import numpy as np
import pytest

from ai.training.cv import (
    Fold,
    aggregate_fold_metrics,
    fold_masks,
    leave_two_subjects_out_folds,
)

SUBJECTS = [f"caucafall_s{index:02d}" for index in range(1, 11)]


def test_five_folds_hold_out_every_subject_exactly_once():
    folds = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=20240917)
    assert len(folds) == 5
    held_out = [subject for fold in folds for subject in fold.test]
    assert sorted(held_out) == sorted(SUBJECTS)
    assert len(held_out) == len(set(held_out))


def test_each_fold_has_six_train_two_val_two_test_without_overlap():
    folds = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=7)
    for fold in folds:
        assert len(fold.train) == 6
        assert len(fold.val) == 2
        assert len(fold.test) == 2
        train, val, test = set(fold.train), set(fold.val), set(fold.test)
        assert train.isdisjoint(val)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)
        assert train | val | test == set(SUBJECTS)


def test_folds_are_deterministic_for_a_seed():
    first = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=123)
    second = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=123)
    assert [fold.to_dict() for fold in first] == [fold.to_dict() for fold in second]


def test_a_different_seed_changes_the_assignment():
    first = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=1)
    second = leave_two_subjects_out_folds(SUBJECTS, folds=5, seed=2)
    assert [fold.test for fold in first] != [fold.test for fold in second]


def test_duplicate_subjects_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        leave_two_subjects_out_folds(["a", "a", "b", "c", "d"], folds=2)


def test_too_few_subjects_are_rejected():
    with pytest.raises(ValueError, match="at least"):
        leave_two_subjects_out_folds(["a", "b", "c"], folds=2)


def test_invalid_fold_count_is_rejected():
    with pytest.raises(ValueError, match="folds must be"):
        leave_two_subjects_out_folds(SUBJECTS, folds=0)


def test_fold_masks_select_only_the_fold_subjects():
    groups = np.array(
        ["caucafall_s01", "caucafall_s02", "caucafall_s03", "caucafall_s04"], dtype=object
    )
    fold = Fold(index=0, train=("caucafall_s03",), val=("caucafall_s04",),
                test=("caucafall_s01", "caucafall_s02"))
    masks = fold_masks(groups, fold)
    assert masks["train"].tolist() == [False, False, True, False]
    assert masks["val"].tolist() == [False, False, False, True]
    assert masks["test"].tolist() == [True, True, False, False]
    assert not np.any(masks["train"] & masks["test"])


def test_aggregate_fold_metrics_reports_mean_and_population_std():
    rows = [{"f1": 0.5, "recall": 1.0}, {"f1": 1.0, "recall": 0.0}]
    summary = aggregate_fold_metrics(rows, keys=("f1", "recall"))
    assert summary["f1"]["mean"] == pytest.approx(0.75)
    assert summary["f1"]["std"] == pytest.approx(0.25)
    assert summary["f1"]["n"] == 2


def test_aggregate_ignores_missing_values():
    rows = [{"f1": 0.5, "roc_auc": None}, {"f1": 0.7, "roc_auc": 0.9}]
    summary = aggregate_fold_metrics(rows, keys=("f1", "roc_auc"))
    assert summary["roc_auc"]["n"] == 1
    assert summary["roc_auc"]["mean"] == pytest.approx(0.9)
    assert summary["roc_auc"]["std"] == pytest.approx(0.0)


def test_aggregate_of_an_all_missing_metric_is_zero_with_n_zero():
    summary = aggregate_fold_metrics([{"roc_auc": None}], keys=("roc_auc",))
    assert summary["roc_auc"] == {"mean": 0.0, "std": 0.0, "n": 0}
