"""Deterministic Leave-2-Subjects-Out cross-validation folds.

The CAUCAFall benchmark in the original evaluation used a single 6/2/2 subject split.
That is not enough evidence: the held-out test split happened to contain the two best-lit
subjects. This module builds **5 folds** in which every subject is held out as test
exactly once, so the 0-lux subjects are evaluated too.

The construction is a pure function of ``(subjects, folds, seed)``:

* shuffle the sorted subject list with a seeded RNG;
* fold ``i`` gets the ``i``-th pair as **test**;
* two of the remaining subjects are **validation** (rotated across folds);
* the other subjects are **training**.

It is deliberately independent of the window data: folds are defined over subject ids,
which is what makes the zero-leakage assertion meaningful.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class Fold:
    """One cross-validation fold, expressed as subject-id tuples."""

    index: int
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "fold": self.index,
            "train_subjects": list(self.train),
            "val_subjects": list(self.val),
            "test_subjects": list(self.test),
        }


def leave_two_subjects_out_folds(
    subjects: Iterable[str],
    *,
    folds: int = 5,
    seed: int = 20240917,
) -> list[Fold]:
    """Build ``folds`` disjoint Leave-2-Subjects-Out folds.

    Raises
    ------
    ValueError
        If there are fewer than ``2 * folds`` subjects, or if the subject list contains
        duplicates.
    """
    unique = [str(subject) for subject in subjects]
    if len(unique) != len(set(unique)):
        raise ValueError("subject ids must be unique")
    unique = sorted(set(unique))
    if folds < 1:
        raise ValueError(f"folds must be >= 1, got {folds}")
    if len(unique) < 2 * folds:
        raise ValueError(
            f"need at least {2 * folds} subjects for {folds} folds of 2 test subjects, "
            f"got {len(unique)}"
        )

    order = list(unique)
    random.Random(int(seed)).shuffle(order)
    result: list[Fold] = []
    for index in range(folds):
        test = tuple(order[2 * index: 2 * index + 2])
        remaining = [subject for subject in order if subject not in test]
        if len(remaining) < 2:
            raise ValueError("not enough remaining subjects for a validation pair")
        start = (2 * index) % len(remaining)
        val = tuple(remaining[(start + offset) % len(remaining)] for offset in (0, 1))
        train = tuple(
            subject for subject in remaining if subject not in set(val)
        )
        result.append(Fold(index=index, train=train, val=val, test=test))
    _assert_fold_invariants(result, unique)
    return result


def _assert_fold_invariants(folds: Sequence[Fold], subjects: Sequence[str]) -> None:
    """Every subject is a test subject exactly once; no subject crosses splits."""
    seen_test: list[str] = []
    expected = set(subjects)
    for fold in folds:
        train, val, test = set(fold.train), set(fold.val), set(fold.test)
        if train & val or train & test or val & test:
            raise AssertionError(f"fold {fold.index}: subject appears in two splits")
        if train | val | test != expected:
            raise AssertionError(f"fold {fold.index}: subjects are missing from the fold")
        if len(test) != 2 or len(val) != 2:
            raise AssertionError(
                f"fold {fold.index}: expected 2 test and 2 validation subjects, "
                f"got {len(test)} and {len(val)}"
            )
        seen_test.extend(fold.test)
    if sorted(seen_test) != sorted(subjects):
        raise AssertionError(
            "each subject must be held out exactly once; got "
            f"{sorted(seen_test)} vs {sorted(subjects)}"
        )


def fold_masks(groups: np.ndarray, fold: Fold) -> dict[str, np.ndarray]:
    """Boolean masks for one fold, over a dataset's window groups."""
    values = np.asarray(groups, dtype=object)
    train = np.array([str(group) in set(fold.train) for group in values], dtype=bool)
    val = np.array([str(group) in set(fold.val) for group in values], dtype=bool)
    test = np.array([str(group) in set(fold.test) for group in values], dtype=bool)
    if np.any(train & val) or np.any(train & test) or np.any(val & test):
        raise AssertionError(f"fold {fold.index}: window groups overlap across splits")
    return {"train": train, "val": val, "test": test}


def aggregate_fold_metrics(
    rows: Sequence[dict[str, float]], keys: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Return ``{key: {"mean": ..., "std": ..., "n": ...}}`` across folds."""
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.asarray(
            [float(row[key]) for row in rows if row.get(key) is not None], dtype=np.float64
        )
        if values.size == 0:
            summary[key] = {"mean": 0.0, "std": 0.0, "n": 0}
            continue
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "n": int(values.size),
        }
    return summary


__all__ = [
    "Fold",
    "aggregate_fold_metrics",
    "fold_masks",
    "leave_two_subjects_out_folds",
]
