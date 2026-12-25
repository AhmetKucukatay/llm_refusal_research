"""Direction comparison utilities for the matched-contrast ablation."""

import torch


def cosine_similarity(first: torch.Tensor, second: torch.Tensor) -> float:
    """Return the cosine similarity of two 1-D directions in float64.

    Raises:
        ValueError: If the inputs are not 1-D, differ in size, or are zero.
    """
    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("Directions must be one-dimensional.")

    if first.shape != second.shape:
        raise ValueError("Directions must have the same size.")

    first = first.to(torch.float64)
    second = second.to(torch.float64)

    first_norm = first.norm()
    second_norm = second.norm()

    if first_norm == 0 or second_norm == 0:
        raise ValueError("Directions must be non-zero.")

    return (first @ second / (first_norm * second_norm)).item()


def norm_match(direction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Rescale ``direction`` to have the same L2 norm as ``reference``.

    This implements ``r'_M = r_M * ||r_A|| / ||r_M||`` so that activation
    addition compares orientation rather than vector magnitude.

    Raises:
        ValueError: If ``direction`` is zero.
    """
    direction_norm = direction.to(torch.float64).norm()

    if direction_norm == 0:
        raise ValueError("Cannot norm-match a zero direction.")

    scale = reference.to(torch.float64).norm() / direction_norm

    return (direction.to(torch.float64) * scale).to(direction.dtype)
