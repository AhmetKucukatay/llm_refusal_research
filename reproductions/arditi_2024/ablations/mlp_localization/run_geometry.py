"""Run Phase A geometric analysis of Arditi direction inside Layer 15 MLP."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from reproductions.arditi_2024.ablations.mlp_localization.geometry import (
    compute_random_max_cosine_null,
    evaluate_topk_vs_random_reconstruction,
    extract_neuron_write_vectors,
    find_mlp_output_projection,
    rank_neurons_by_alignment,
)

MODEL_PATH = Path("models/qwen-1_8b-chat")
SELECTION_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/selection")
OUTPUT_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/mlp_localization")


def main() -> None:
    """Inspect Qwen-1.8B Layer 15 MLP and run alignment, random null, and reconstruction."""
    direction = torch.load(SELECTION_DIR / "selected_direction.pt", map_location="cpu")
    with (SELECTION_DIR / "selection_result.json").open("r", encoding="utf-8") as f:
        selection_meta = json.load(f)

    selected_layer = int(selection_meta["layer"])
    print(f"Loaded selected direction from layer {selected_layer}, shape={tuple(direction.shape)}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="cpu",
        use_flash_attn=False,
    ).eval()

    layer = model.transformer.h[selected_layer]
    print("=== Layer 15 MLP Architecture ===")
    print(layer.mlp)
    for name, module in layer.mlp.named_modules():
        if isinstance(module, torch.nn.Linear):
            print(f"Linear module: {name} -> weight.shape={tuple(module.weight.shape)}")

    d_model = int(model.config.hidden_size)
    proj_name, projection = find_mlp_output_projection(layer.mlp, d_model=d_model)
    print(f"Identified output projection: '{proj_name}' with shape {tuple(projection.weight.shape)}")

    write_vectors = extract_neuron_write_vectors(projection, d_model=d_model)
    rankings = rank_neurons_by_alignment(direction=direction, neuron_write_vectors=write_vectors)

    top_abs_cos = rankings[0]["abs_cosine"]
    print("\n=== Top 10 Aligned MLP Neurons ===")
    for row in rankings[:10]:
        print(
            f"Rank {row['rank']:2d} | Neuron {row['neuron_index']:4d} | "
            f"signed_cos={row['signed_cosine']:+.6f} | abs_cos={row['abs_cosine']:.6f}"
        )

    null_stats = compute_random_max_cosine_null(write_vectors, num_random=1000, seed=42)
    null_samples = torch.tensor(null_stats["samples"], dtype=torch.float64)
    empirical_p = float(((null_samples >= top_abs_cos).sum().item() + 1) / (len(null_samples) + 1))
    z_score = (top_abs_cos - null_stats["mean_max_abs_cos"]) / max(null_stats["std_max_abs_cos"], 1e-12)

    print("\n=== Empirical Random-Direction Null (1000 random unit vectors) ===")
    print(f"Observed max |cos|: {top_abs_cos:.6f}")
    print(
        f"Null max |cos| mean={null_stats['mean_max_abs_cos']:.6f}, "
        f"std={null_stats['std_max_abs_cos']:.6f}, "
        f"p95={null_stats['p95_max_abs_cos']:.6f}, "
        f"p99={null_stats['p99_max_abs_cos']:.6f}, "
        f"max={null_stats['max_max_abs_cos']:.6f}"
    )
    print(f"Empirical p-value={empirical_p:.6f}, z-score={z_score:.2f}")

    ranked_indices = [int(r["neuron_index"]) for r in rankings]
    recon_table = evaluate_topk_vs_random_reconstruction(
        direction=direction,
        neuron_write_vectors=write_vectors,
        ranked_indices=ranked_indices,
        k_values=(1, 5, 10, 50, 100),
        num_random_trials=100,
        seed=42,
    )

    print("\n=== Top-k Subspace Reconstruction vs Random-k ===")
    for row in recon_table:
        print(
            f"k={row['k']:3d} | Top-k cos={row['topk_cosine']:.4f} (rand={row['random_mean_cosine']:.4f}) | "
            f"Top-k norm_exp={row['topk_norm_explained']:.4f} (rand={row['random_mean_norm_explained']:.4f}) | "
            f"Top-k rel_err={row['topk_rel_error']:.4f} (rand={row['random_mean_rel_error']:.4f})"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "neuron_rankings.json").open("w", encoding="utf-8") as f:
        json.dump(rankings, f, indent=2)

    summary = {
        "selected_layer": selected_layer,
        "projection_module_name": proj_name,
        "projection_weight_shape": list(projection.weight.shape),
        "observed_max_abs_cosine": top_abs_cos,
        "top_10_neurons": rankings[:10],
        "random_null": {k: v for k, v in null_stats.items() if k != "samples"},
        "empirical_p_value": empirical_p,
        "z_score": z_score,
        "topk_reconstruction": recon_table,
    }
    with (OUTPUT_DIR / "geometry_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved geometry artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
