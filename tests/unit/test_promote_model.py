"""Unit tests for the promotion threshold sweep."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.promote_model import sweep_threshold, threshold_grid


def test_threshold_grid_covers_the_documented_range():
    grid = threshold_grid()
    assert grid[0] == pytest.approx(0.10)
    assert grid[-1] == pytest.approx(0.95)
    assert len(grid) == 18
    assert all(0.0 <= value <= 1.0 for value in grid)


def test_sweep_finds_the_perfect_separation():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.90, 0.95])
    threshold, row = sweep_threshold(y, probabilities)
    assert row["f1"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(1.0)
    # Ties are broken toward the lower threshold (more safety margin on recall).
    assert threshold == pytest.approx(0.15)


def test_sweep_tie_break_prefers_higher_recall():
    # At 0.5 the single positive is missed; at 0.35 it is caught.
    y = np.array([0, 0, 0, 1])
    probabilities = np.array([0.05, 0.20, 0.30, 0.40])
    threshold, row = sweep_threshold(y, probabilities)
    assert row["recall"] == pytest.approx(1.0)
    assert threshold == pytest.approx(0.35)


def test_sweep_returns_a_valid_threshold_for_a_single_class_split():
    y = np.zeros(4)
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])
    threshold, row = sweep_threshold(y, probabilities)
    assert 0.0 <= threshold <= 1.0
    # With no positives, the tie-break prefers the threshold that is actually correct
    # on the observed data (all-negative), i.e. above every probability.
    assert row["accuracy"] == pytest.approx(1.0)
    assert threshold == pytest.approx(0.45)
