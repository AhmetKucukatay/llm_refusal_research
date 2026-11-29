"""Controlled forward pre-hooks for zeroing selected intermediate MLP neurons."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch
from torch import nn


def make_zero_neuron_pre_hook(neuron_indices: Sequence[int]):
    """Create a forward pre-hook that zeroes specified last-dimension neuron coordinates."""
    idx_list = [int(i) for i in neuron_indices]

    def hook_fn(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
        hidden = inputs[0]
        if len(idx_list) == 0:
            return inputs
        idx_tensor = torch.as_tensor(idx_list, dtype=torch.long, device=hidden.device)
        modified = hidden.clone()
        modified[..., idx_tensor] = 0
        return (modified, *inputs[1:])

    return hook_fn


@contextmanager
def temporary_zero_neuron_ablation(
    projection_module: nn.Module,
    neuron_indices: Sequence[int],
):
    """Context manager that registers a neuron zero-ablation pre-hook and always removes it."""
    handle = projection_module.register_forward_pre_hook(
        make_zero_neuron_pre_hook(neuron_indices)
    )
    try:
        yield handle
    finally:
        handle.remove()
