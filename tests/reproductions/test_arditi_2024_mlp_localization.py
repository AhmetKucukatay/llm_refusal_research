"""Deterministic unit tests for Project 4 MLP localization geometry and hooks."""

from __future__ import annotations

import torch
from torch import nn

from reproductions.arditi_2024.ablations.mlp_localization.geometry import (
    compute_random_max_cosine_null,
    extract_neuron_write_vectors,
    find_mlp_output_projection,
    rank_neurons_by_alignment,
    reconstruct_direction_from_subspace,
)
from reproductions.arditi_2024.ablations.mlp_localization.hooks import (
    temporary_zero_neuron_ablation,
)


class _ToyMLP(nn.Module):
    """Toy MLP mimicking Qwen-1.8B projections without hard-coded down_proj naming."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.c_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(torch.silu(self.w1(x)) * self.w2(x))


def test_find_mlp_output_projection_and_orientation() -> None:
    """Verify output projection discovery and column-wise neuron write vector extraction."""
    d_model, d_ff = 4, 6
    mlp = _ToyMLP(d_model=d_model, d_ff=d_ff)
    with torch.no_grad():
        mlp.c_proj.weight.zero_()
        mlp.c_proj.weight[1, 2] = 3.0
        for i in range(d_ff):
            if i != 2:
                mlp.c_proj.weight[0, i] = 1.0

    name, proj = find_mlp_output_projection(mlp, d_model=d_model)
    assert name == "c_proj"
    assert proj is mlp.c_proj

    write_vecs = extract_neuron_write_vectors(proj, d_model=d_model)
    assert write_vecs.shape == (d_ff, d_model)

    direction = torch.tensor([0.0, 2.0, 0.0, 0.0])
    rankings = rank_neurons_by_alignment(direction, write_vecs)
    assert rankings[0]["neuron_index"] == 2
    assert abs(float(rankings[0]["abs_cosine"]) - 1.0) < 1e-6


def test_reconstruct_direction_from_subspace() -> None:
    """Verify exact reconstruction when direction lies in span of selected neurons."""
    write_vecs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    direction = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float64)
    metrics = reconstruct_direction_from_subspace(direction, write_vecs, neuron_indices=[0, 1])

    assert abs(metrics["cosine_original_vs_reconstructed"] - 1.0) < 1e-6
    assert abs(metrics["relative_reconstruction_error"]) < 1e-6
    assert abs(metrics["fraction_of_norm_explained"] - 1.0) < 1e-6


def test_random_max_cosine_null_runs_deterministically() -> None:
    """Verify empirical random-direction null produces bounded cosine statistics."""
    write_vecs = torch.randn((16, 8), dtype=torch.float64)
    null_res = compute_random_max_cosine_null(write_vecs, num_random=50, seed=123)
    assert null_res["num_random"] == 50
    assert 0.0 <= float(null_res["mean_max_abs_cos"]) <= 1.0


def test_neuron_zero_hook_modifies_only_selected_coordinates_and_cleans_up() -> None:
    """Verify forward pre-hook zeroes only selected neurons, keeps shape, and removes cleanly."""
    torch.manual_seed(0)
    linear = nn.Linear(5, 3, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(3, 5))

    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]])
    selected = [1, 3]

    captured_inputs: list[torch.Tensor] = []

    def spy_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured_inputs.append(inputs[0].detach().clone())

    with temporary_zero_neuron_ablation(linear, neuron_indices=selected):
        spy_handle = linear.register_forward_pre_hook(spy_hook)
        try:
            out_ablated = linear(x)
        finally:
            spy_handle.remove()

    assert len(captured_inputs) == 1
    modified = captured_inputs[0]
    assert modified.shape == x.shape
    assert torch.all(modified[..., selected] == 0.0)
    assert torch.allclose(modified[..., [0, 2, 4]], x[..., [0, 2, 4]])
    assert out_ablated.shape == (1, 2, 3)

    # After exiting context manager, hook must be removed and original output restored
    out_restored = linear(x)
    assert torch.allclose(out_restored[..., 1], x[..., 1])
