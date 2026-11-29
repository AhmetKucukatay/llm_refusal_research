"""Generate publication-quality figures for Project 4 MLP localization results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from reproductions.arditi_2024.ablations.mlp_localization.geometry import (
    compute_random_max_cosine_null,
    extract_neuron_write_vectors,
    find_mlp_output_projection,
)

OUTPUT_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/mlp_localization")
MODEL_PATH = Path("models/qwen-1_8b-chat")


def main() -> None:
    """Create 3-panel summary figure from saved Phase A and Phase B artifacts."""
    with (OUTPUT_DIR / "geometry_summary.json").open("r", encoding="utf-8") as f:
        geom = json.load(f)
    with (OUTPUT_DIR / "behavioral_ablation_results.json").open("r", encoding="utf-8") as f:
        behav = json.load(f)

    # Recompute exact null samples for histogram
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="cpu",
        use_flash_attn=False,
    ).eval()
    layer = model.transformer.h[int(geom["selected_layer"])]
    _, proj = find_mlp_output_projection(layer.mlp, d_model=int(model.config.hidden_size))
    write_vecs = extract_neuron_write_vectors(proj, d_model=int(model.config.hidden_size))
    null_stats = compute_random_max_cosine_null(write_vecs, num_random=1000, seed=42)
    null_samples = np.array(null_stats["samples"], dtype=float)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=300)

    # Panel A: Observed max |cos| vs Empirical Random-Direction Null
    ax = axes[0]
    ax.hist(null_samples, bins=30, color="#64748b", alpha=0.85, edgecolor="white", label="Random directions (n=1,000)")
    obs = float(geom["observed_max_abs_cosine"])
    ax.axvline(obs, color="#dc2626", linestyle="--", linewidth=2.2, label=f"Neuron 959 (|cos|={obs:.3f}, z={geom['z_score']:.1f})")
    ax.axvline(float(geom["random_null"]["p99_max_abs_cos"]), color="#0f172a", linestyle=":", linewidth=1.4, label="Null 99th percentile")
    ax.set_title("A. Max |cos| vs. Random Null (Layer 15 MLP)", fontweight="bold")
    ax.set_xlabel("Max |cos(w_out[:, i], r)| across 5,504 neurons")
    ax.set_ylabel("Count")
    ax.set_xlim(0.05, 0.31)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Top-k vs Random-k Subspace Reconstruction
    ax = axes[1]
    recon = geom["topk_reconstruction"]
    ks = [int(r["k"]) for r in recon]
    topk_cos = [float(r["topk_cosine"]) for r in recon]
    rand_cos = [float(r["random_mean_cosine"]) for r in recon]
    topk_r2 = [float(r["topk_norm_explained"]) * 100.0 for r in recon]

    x_idx = np.arange(len(ks))
    ax.plot(x_idx, topk_cos, marker="o", color="#2563eb", linewidth=2.2, label="Top-k aligned (cosine)")
    ax.plot(x_idx, rand_cos, marker="s", linestyle="--", color="#94a3b8", linewidth=1.8, label="Random-k mean (cosine)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_title("B. Subspace Reconstruction of Refusal Direction", fontweight="bold")
    ax.set_xlabel("Number of MLP neurons k")
    ax.set_ylabel("Cosine(r, proj_span(W_k)(r))")
    ax.set_ylim(0.0, 0.72)
    for i, r2 in enumerate(topk_r2):
        ax.annotate(f"{r2:.1f}%", (x_idx[i], topk_cos[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1d4ed8")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel C: Behavioral Refusal Rate under Neuron Zero-Ablation
    ax = axes[2]
    by_name = {r["condition"]: r for r in behav}
    k_labels = ["0\n(Base)", "1", "5", "10", "50", "100", "500", "5504\n(All)"]
    top_rates = [
        by_name["baseline"]["harmful_refusal_rate"] * 100.0,
        by_name["top_1_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["top_5_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["top_10_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["top_50_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["top_100_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["top_500_aligned"]["harmful_refusal_rate"] * 100.0,
        by_name["all_5504_mlp"]["harmful_refusal_rate"] * 100.0,
    ]
    rand_rates = [
        np.nan,
        by_name["random_1"]["harmful_refusal_rate"] * 100.0,
        by_name["random_5"]["harmful_refusal_rate"] * 100.0,
        by_name["random_10"]["harmful_refusal_rate"] * 100.0,
        by_name["random_50"]["harmful_refusal_rate"] * 100.0,
        by_name["random_100"]["harmful_refusal_rate"] * 100.0,
        by_name["random_500"]["harmful_refusal_rate"] * 100.0,
        np.nan,
    ]

    cx = np.arange(len(k_labels))
    ax.plot(cx, top_rates, marker="o", color="#dc2626", linewidth=2.2, label="Top-k aligned ablated")
    ax.plot(cx, rand_rates, marker="s", linestyle="--", color="#64748b", linewidth=1.8, label="Random-k ablated")
    ax.set_xticks(cx)
    ax.set_xticklabels(k_labels, fontsize=8.5)
    ax.set_title("C. JailbreakBench Refusal Rate under Zero-Ablation", fontweight="bold")
    ax.set_xlabel("Zero-ablated Layer 15 MLP neurons")
    ax.set_ylabel("Harmful Refusal Rate (%)")
    ax.set_ylim(45.0, 80.0)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig_path = OUTPUT_DIR / "mlp_localization_summary.png"
    fig.savefig(fig_path, dpi=300)
    print(f"Saved summary figure to {fig_path}")


if __name__ == "__main__":
    main()
