
"""Unit tests for geometric control sampling and statistics."""

import pytest

from reproductions.arditi_2024.ablations.matched_contrasts.geometry_control import (
    sample_subset_indices,
    summarize_values,
)


def test_sampling_is_deterministic():
    """The same seed produces the same subset."""
    first = sample_subset_indices(20, 10, 42)
    second = sample_subset_indices(20, 10, 42)

    assert first == second


def test_sampling_has_unique_valid_indices():
    """Sampling returns the requested number of unique valid indices."""
    indices = sample_subset_indices(20, 10, 42)

    assert len(indices) == 10
    assert len(set(indices)) == 10
    assert all(0 <= index < 20 for index in indices)


def test_different_seeds_produce_different_subsets():
    """Different fixed seeds produce different sampled subsets."""
    first = sample_subset_indices(20, 10, 42)
    second = sample_subset_indices(20, 10, 43)

    assert first != second


def test_invalid_sample_size():
    """Sampling more elements than available raises an error."""
    with pytest.raises(ValueError):
        sample_subset_indices(10, 11, 42)


def test_summary_statistics():
    """Summary statistics match manually computed values."""
    result = summarize_values([1.0, 2.0, 3.0])

    assert result["mean"] == pytest.approx(2.0)
    assert result["std"] == pytest.approx(1.0)
    assert result["min"] == 1.0
    assert result["max"] == 3.0
