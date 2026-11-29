"""Geometric alignment, random null, and top-k subspace reconstruction utilities."""

from __future__ import annotations

import torch
from torch import nn


def find_mlp_output_projection(mlp_module: nn.Module, d_model: int) -> tuple[str, nn.Linear]:
    """Identify the MLP output projection mapping d_ff -> d_model without hard-coding names."""
    candidates: list[tuple[str, nn.Linear]] = []
    for name, module in mlp_module.named_modules():
        if isinstance(module, nn.Linear):
            out_features, in_features = module.weight.shape
            if out_features == d_model and in_features != d_model:
                candidates.append((name, module))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 MLP output projection with out_features={d_model}, found {len(candidates)}: "
            f"{[(n, tuple(m.weight.shape)) for n, m in candidates]}"
        )
    return candidates[0]


def extract_neuron_write_vectors(projection: nn.Linear, d_model: int) -> torch.Tensor:
    """Extract normalized residual write vectors [d_ff, d_model] from projection weight [d_model, d_ff]."""
    assert projection.weight.ndim == 2, f"Expected 2D weight, got {projection.weight.ndim}D"
    assert projection.weight.shape[0] == d_model, (
        f"Expected projection.weight.shape[0] == {d_model}, got {projection.weight.shape[0]}"
    )
    # PyTorch Linear weight is [out_features, in_features] = [d_model, d_ff].
    # Neuron i writes along column weight[:, i], so transpose to [d_ff, d_model].
    write_vectors = projection.weight.detach().to(torch.float64).T.contiguous()
    norms = write_vectors.norm(dim=-1, keepdim=True)
    assert torch.all(norms > 0), "Found zero-norm neuron write vector."
    return write_vectors / norms


def rank_neurons_by_alignment(
    direction: torch.Tensor,
    neuron_write_vectors: torch.Tensor,
) -> list[dict[str, float | int]]:
    """Compute signed and absolute cosine similarity for every neuron and rank descending by |cos|."""
    d_ff, d_model = neuron_write_vectors.shape
    assert direction.shape == (d_model,), f"Expected direction shape {(d_model,)}, got {tuple(direction.shape)}"

    r = direction.detach().to(torch.float64)
    r_norm = r.norm()
    assert r_norm > 0, "Direction vector must have non-zero norm."
    r = r / r_norm

    unit_w = neuron_write_vectors.to(torch.float64)
    unit_w = unit_w / unit_w.norm(dim=-1, keepdim=True)

    signed_cos = unit_w @ r
    abs_cos = signed_cos.abs()
    order = torch.argsort(abs_cos, descending=True)

    rankings: list[dict[str, float | int]] = []
    for rank_idx, neuron_idx_tensor in enumerate(order, start=1):
        idx = int(neuron_idx_tensor.item())
        rankings.append(
            {
                "rank": rank_idx,
                "neuron_index": idx,
                "signed_cosine": float(signed_cos[idx].item()),
                "abs_cosine": float(abs_cos[idx].item()),
            }
        )
    return rankings


def compute_random_max_cosine_null(
    neuron_write_vectors: torch.Tensor,
    num_random: int = 1000,
    seed: int = 42,
) -> dict[str, float | list[float]]:
    """Generate random unit vectors in residual space and compute max |cos| null distribution."""
    _, d_model = neuron_write_vectors.shape
    unit_w = neuron_write_vectors.to(torch.float64)
    unit_w = unit_w / unit_w.norm(dim=-1, keepdim=True)

    gen = torch.Generator(device=unit_w.device)
    gen.manual_seed(seed)
    rand_vecs = torch.randn((num_random, d_model), generator=gen, dtype=torch.float64, device=unit_w.device)
    rand_vecs = rand_vecs / rand_vecs.norm(dim=-1, keepdim=True)

    # [num_random, d_ff]
    cos_matrix = (rand_vecs @ unit_w.T).abs()
    max_cos = cos_matrix.max(dim=-1).values

    return {
        "num_random": num_random,
        "mean_max_abs_cos": float(max_cos.mean().item()),
        "std_max_abs_cos": float(max_cos.std(unbiased=True).item()),
        "p95_max_abs_cos": float(torch.quantile(max_cos, 0.95).item()),
        "p99_max_abs_cos": float(torch.quantile(max_cos, 0.99).item()),
        "max_max_abs_cos": float(max_cos.max().item()),
        "samples": [float(x) for x in max_cos.tolist()],
    }


def reconstruct_direction_from_subspace(
    direction: torch.Tensor,
    neuron_write_vectors: torch.Tensor,
    neuron_indices: list[int] | torch.Tensor,
) -> dict[str, float]:
    """Project direction onto the linear span of selected neuron write vectors."""
    d_ff, d_model = neuron_write_vectors.shape
    assert direction.shape == (d_model,), f"Expected direction shape {(d_model,)}, got {tuple(direction.shape)}"

    r = direction.detach().to(torch.float64)
    r_norm = r.norm()
    assert r_norm > 0, "Direction vector must have non-zero norm."
    r_unit = r / r_norm

    idx_tensor = torch.as_tensor(neuron_indices, dtype=torch.long, device=neuron_write_vectors.device)
    assert idx_tensor.ndim == 1 and idx_tensor.numel() > 0, "neuron_indices must be a non-empty 1D sequence."

    sub_vectors = neuron_write_vectors[idx_tensor].to(torch.float64).T  # [d_model, k]
    q, _ = torch.linalg.qr(sub_vectors, mode="reduced")  # Orthonormal basis [d_model, rank]
    r_hat = q @ (q.T @ r_unit)

    hat_norm = r_hat.norm()
    if hat_norm > 1e-12:
        cos_sim = float(torch.dot(r_unit, r_hat / hat_norm).item())
    else:
        cos_sim = 0.0

    rel_error = float((r_unit - r_hat).norm().item())
    norm_fraction_sq = float((hat_norm.pow(2)).item())
    norm_ratio = float(hat_norm.item())

    return {
        "cosine_original_vs_reconstructed": cos_sim,
        "relative_reconstruction_error": rel_error,
        "fraction_of_norm_explained": norm_fraction_sq,
        "reconstructed_norm_ratio": norm_ratio,
    }


def evaluate_topk_vs_random_reconstruction(
    direction: torch.Tensor,
    neuron_write_vectors: torch.Tensor,
    ranked_indices: list[int],
    k_values: tuple[int, ...] = (1, 5, 10, 50, 100),
    num_random_trials: int = 100,
    seed: int = 42,
) -> list[dict[str, float | int]]:
    """Compare top-k aligned neuron subspace reconstruction against random k-neuron sets."""
    d_ff, _ = neuron_write_vectors.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    results: list[dict[str, float | int]] = []
    for k in k_values:
        topk_metrics = reconstruct_direction_from_subspace(
            direction=direction,
            neuron_write_vectors=neuron_write_vectors,
            neuron_indices=ranked_indices[:k],
        )

        rand_cos: list[float] = []
        rand_err: list[float] = []
        rand_frac: list[float] = []
        for _ in range(num_random_trials):
            perm = torch.randperm(d_ff, generator=gen)[:k].tolist()
            m = reconstruct_direction_from_subspace(
                direction=direction,
                neuron_write_vectors=neuron_write_vectors,
                neuron_indices=perm,
            )
            rand_cos.append(m["cosine_original_vs_reconstructed"])
            rand_err.append(m["relative_reconstruction_error"])
            rand_frac.append(m["fraction_of_norm_explained"])

        results.append(
            {
                "k": k,
                "topk_cosine": topk_metrics["cosine_original_vs_reconstructed"],
                "topk_rel_error": topk_metrics["relative_reconstruction_error"],
                "topk_norm_explained": topk_metrics["fraction_of_norm_explained"],
                "random_mean_cosine": sum(rand_cos) / len(rand_cos),
                "random_mean_rel_error": sum(rand_err) / len(rand_err),
                "random_mean_norm_explained": sum(rand_frac) / len(rand_frac),
            }
        )
    return results
