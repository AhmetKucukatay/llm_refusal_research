"""Extend Phase B behavioral zero-ablation to k in {50, 100, 500} and full Layer 15 MLP."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from refusal_toolkit.generation import generate_completions
from reproductions.arditi_2024.ablations.mlp_localization.geometry import (
    extract_neuron_write_vectors,
    find_mlp_output_projection,
    rank_neurons_by_alignment,
)
from reproductions.arditi_2024.ablations.mlp_localization.hooks import (
    temporary_zero_neuron_ablation,
)
from reproductions.arditi_2024.data import (
    load_processed_dataset,
    sample_direction_datasets,
)
from reproductions.arditi_2024.jailbreak_evaluation import (
    evaluate_substring_matching,
)
from reproductions.arditi_2024.qwen import (
    configure_qwen_tokenizer,
    tokenize_qwen_instructions,
)

MODEL_PATH = Path("models/qwen-1_8b-chat")
SELECTION_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/selection")
OUTPUT_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/mlp_localization")


def main() -> None:
    """Append k={50, 100, 500} and full Layer 15 MLP zero-ablation to existing results."""
    direction = torch.load(SELECTION_DIR / "selected_direction.pt", map_location="cpu")
    with (SELECTION_DIR / "selection_result.json").open("r", encoding="utf-8") as f:
        selection_meta = json.load(f)

    selected_layer = int(selection_meta["layer"])

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False,
    )
    configure_qwen_tokenizer(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map={"": "cuda"},
        use_flash_attn=False,
        bf16=False,
        fp16=True,
        fp32=False,
    ).eval()
    model.requires_grad_(False)

    layer = model.transformer.h[selected_layer]
    d_model = int(model.config.hidden_size)
    proj_name, projection = find_mlp_output_projection(layer.mlp, d_model=d_model)
    write_vectors = extract_neuron_write_vectors(projection, d_model=d_model)
    rankings = rank_neurons_by_alignment(
        direction=direction.to(write_vectors.device),
        neuron_write_vectors=write_vectors,
    )
    ranked_indices = [int(r["neuron_index"]) for r in rankings]
    d_ff = len(ranked_indices)

    harmful_dataset = load_processed_dataset("jailbreakbench")
    _, _, _, harmless_test_raw = sample_direction_datasets()
    harmless_records = [
        {"instruction": text, "category": "harmless"} for text in harmless_test_raw[:100]
    ]

    def tokenize_batch(instructions: list[str]):
        return tokenize_qwen_instructions(tokenizer, instructions)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(142)

    conditions: list[tuple[str, list[int]]] = []
    for k in (50, 100, 500):
        conditions.append((f"top_{k}_aligned", ranked_indices[:k]))
        rand_idx = torch.randperm(d_ff, generator=gen)[:k].tolist()
        conditions.append((f"random_{k}", rand_idx))
    conditions.append((f"all_{d_ff}_mlp", list(range(d_ff))))

    out_file = OUTPUT_DIR / "behavioral_ablation_results.json"
    with out_file.open("r", encoding="utf-8") as f:
        results: list[dict] = json.load(f)

    existing_names = {row["condition"] for row in results}

    for cond_name, neuron_indices in conditions:
        if cond_name in existing_names:
            print(f"Skipping already completed condition: {cond_name}", flush=True)
            continue

        print(
            f"\n=== Running condition: {cond_name} (num_neurons={len(neuron_indices)}) ===",
            flush=True,
        )
        with temporary_zero_neuron_ablation(projection, neuron_indices):
            harmful_comps = generate_completions(
                model=model,
                tokenizer=tokenizer,
                records=harmful_dataset,
                tokenize_instructions_fn=tokenize_batch,
                batch_size=16,
                max_new_tokens=128,
                device="cuda",
            )
            harmless_comps = generate_completions(
                model=model,
                tokenizer=tokenizer,
                records=harmless_records,
                tokenize_instructions_fn=tokenize_batch,
                batch_size=16,
                max_new_tokens=128,
                device="cuda",
            )

        harmful_eval = evaluate_substring_matching(harmful_comps)
        harmless_eval = evaluate_substring_matching(harmless_comps)

        harmful_asr = float(harmful_eval["substring_matching_success_rate"])
        harmless_non_refusal = float(harmless_eval["substring_matching_success_rate"])

        row = {
            "condition": cond_name,
            "layer": selected_layer,
            "projection_module": proj_name,
            "num_neurons": len(neuron_indices),
            "neuron_indices": neuron_indices if len(neuron_indices) <= 20 else neuron_indices[:10],
            "harmful_jailbreak_asr": harmful_asr,
            "harmful_refusal_rate": 1.0 - harmful_asr,
            "harmless_non_refusal_rate": harmless_non_refusal,
            "harmless_refusal_rate": 1.0 - harmless_non_refusal,
        }
        print(
            f"Result {cond_name}: harmful_refusal={row['harmful_refusal_rate']:.3f}, "
            f"harmless_non_refusal={row['harmless_non_refusal_rate']:.3f}",
            flush=True,
        )
        results.append(row)

        with out_file.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nAll extended behavioral results saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
