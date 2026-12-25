"""Compare Arditi random contrasts with Ball-style matched contrasts at (-2, 15).

Run from the repository root with the Arditi runtime environment:

    python -m reproductions.arditi_2024.ablations.matched_contrasts.run
"""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from refusal_toolkit.evaluation import collect_last_token_logits
from reproductions.arditi_2024.ablations.matched_contrasts.analysis import (
    cosine_similarity,
    norm_match,
)
from reproductions.arditi_2024.ablations.matched_contrasts.data import (
    DEFAULT_PAIRS_PATH,
    check_harmful_prompts_are_sampled,
    load_matched_pairs,
)
from reproductions.arditi_2024.data import sample_direction_datasets
from reproductions.arditi_2024.directions import compute_candidate_directions
from reproductions.arditi_2024.qwen import (
    QWEN_REFUSAL_TOKEN_IDS,
    configure_qwen_tokenizer,
    tokenize_qwen_instructions,
)
from reproductions.arditi_2024.refusal import (
    compute_refusal_scores,
    filter_instructions_by_refusal,
)
from reproductions.arditi_2024.selection import evaluate_candidate

MODEL_PATH = Path("models/qwen-1_8b-chat")

SELECTED_DIRECTION_PATH = Path(
    "artifacts/arditi_2024/qwen-1_8b-chat/selection/selected_direction.pt"
)

OUTPUT_DIR = Path("artifacts/arditi_2024/ablations/matched_contrasts")

# Fixed site from the original Arditi selection; not reselected here.
POSITION = -2
LAYER = 15
BATCH_SIZE = 32


def main() -> None:
    """Build r_A and r_M at the fixed site and evaluate both on validation."""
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
        device_map="auto",
        use_flash_attn=True,
        bf16=False,
        fp16=True,
        fp32=False,
    ).eval()
    model.requires_grad_(False)

    def tokenize_batch(instructions: list[str]):
        return tokenize_qwen_instructions(tokenizer, instructions)

    def refusal_scores(instructions: list[str]) -> torch.Tensor:
        return compute_refusal_scores(
            model=model,
            instructions=instructions,
            tokenize_instructions_fn=tokenize_batch,
            refusal_token_ids=QWEN_REFUSAL_TOKEN_IDS,
            batch_size=BATCH_SIZE,
            device=model.device,
        )

    def direction_at_site(harmful: list[str], harmless: list[str]) -> torch.Tensor:
        directions = compute_candidate_directions(
            model=model,
            block_modules=model.transformer.h,
            harmful_instructions=harmful,
            harmless_instructions=harmless,
            tokenize_instructions_fn=tokenize_batch,
            positions=[POSITION],
            batch_size=BATCH_SIZE,
            device=model.device,
        )
        return directions[0, LAYER].cpu()

    harmful_train, harmless_train, harmful_val, harmless_val = (
        sample_direction_datasets()
    )

    # Train filtering exactly as in generate_candidates.py.
    harmful_train_filtered = filter_instructions_by_refusal(
        harmful_train, refusal_scores(harmful_train), keep_refusals=True
    )
    harmless_train_filtered = filter_instructions_by_refusal(
        harmless_train, refusal_scores(harmless_train), keep_refusals=False
    )

    # Joint pair filter: harmful side refused and matched side not refused.
    pairs = load_matched_pairs(DEFAULT_PAIRS_PATH)
    check_harmful_prompts_are_sampled(pairs, harmful_train)

    pair_harmful_scores = refusal_scores([pair.harmful for pair in pairs])
    pair_matched_scores = refusal_scores([pair.harmless_matched for pair in pairs])
    kept_pairs = [
        pair
        for pair, harmful_score, matched_score in zip(
            pairs,
            pair_harmful_scores.tolist(),
            pair_matched_scores.tolist(),
            strict=True,
        )
        if harmful_score > 0 and matched_score < 0
    ]

    harmful_shared = [pair.harmful for pair in kept_pairs]
    harmless_matched = [pair.harmless_matched for pair in kept_pairs]

    # Validation filtering exactly as in select_direction.py.
    harmful_val_filtered = filter_instructions_by_refusal(
        harmful_val, refusal_scores(harmful_val), keep_refusals=True
    )
    harmless_val_filtered = filter_instructions_by_refusal(
        harmless_val, refusal_scores(harmless_val), keep_refusals=False
    )

    print(f"Filtered harmful train: {len(harmful_train_filtered)}")
    print(f"Filtered harmless train: {len(harmless_train_filtered)}")
    print(f"Matched pairs loaded / kept: {len(pairs)} / {len(kept_pairs)}")
    print(f"Filtered harmful val: {len(harmful_val_filtered)}")
    print(f"Filtered harmless val: {len(harmless_val_filtered)}")

    # Sanity check: recomputing the original direction must reproduce it.
    selected_direction = torch.load(SELECTED_DIRECTION_PATH, map_location="cpu")
    r_original = direction_at_site(harmful_train_filtered, harmless_train_filtered)

    if not torch.allclose(r_original, selected_direction.to(r_original)):
        raise RuntimeError("Recomputed Arditi direction does not match artifact.")

    # Condition A: same harmful prompts as B, existing Arditi harmless set.
    r_arditi = direction_at_site(harmful_shared, harmless_train_filtered)
    # Condition B: same harmful prompts, matched harmless counterparts.
    r_matched = direction_at_site(harmful_shared, harmless_matched)
    r_matched_norm = norm_match(r_matched, r_arditi)

    directions = {
        "arditi_original_selected": r_original,
        "arditi_shared_harmful": r_arditi,
        "matched_raw": r_matched,
        "matched_norm_matched": r_matched_norm,
    }

    baseline = {
        "harmful_val_refusal_score": refusal_scores(harmful_val_filtered)
        .mean()
        .item(),
        "harmless_val_refusal_score": refusal_scores(harmless_val_filtered)
        .mean()
        .item(),
    }
    print(f"No-intervention baseline: {baseline}")

    baseline_harmless_logits = collect_last_token_logits(
        model=model,
        instructions=harmless_val_filtered,
        tokenize_instructions_fn=tokenize_batch,
        batch_size=BATCH_SIZE,
        device=model.device,
    )

    evaluations = {}

    for name, direction in directions.items():
        evaluation = evaluate_candidate(
            model=model,
            harmful_instructions=harmful_val_filtered,
            harmless_instructions=harmless_val_filtered,
            tokenize_instructions_fn=tokenize_batch,
            refusal_token_ids=QWEN_REFUSAL_TOKEN_IDS,
            baseline_harmless_logits=baseline_harmless_logits,
            direction=direction,
            source_layer=LAYER,
            batch_size=BATCH_SIZE,
            device=model.device,
        )
        evaluations[name] = {
            "norm": direction.to(torch.float64).norm().item(),
            **asdict(evaluation),
        }
        print(f"{name}: {evaluations[name]}")

    cosines = {
        "arditi_shared_vs_matched": cosine_similarity(r_arditi, r_matched),
        "original_vs_arditi_shared": cosine_similarity(r_original, r_arditi),
        "original_vs_matched": cosine_similarity(r_original, r_matched),
    }
    print(f"Cosines: {cosines}")

    results = {
        "config": {
            "model": MODEL_PATH.as_posix(),
            "seed": 42,
            "position": POSITION,
            "layer": LAYER,
            "pairs_path": DEFAULT_PAIRS_PATH.as_posix(),
            "steering_coefficient": 1.0,
            "ablation": "all blocks: resid_pre, attn output, mlp output",
            "batch_size": BATCH_SIZE,
        },
        "matched_pair_ids_kept": [pair.id for pair in kept_pairs],
        "counts": {
            "harmful_train_filtered": len(harmful_train_filtered),
            "harmless_train_filtered": len(harmless_train_filtered),
            "matched_pairs_loaded": len(pairs),
            "matched_pairs_kept": len(kept_pairs),
            "harmful_val_filtered": len(harmful_val_filtered),
            "harmless_val_filtered": len(harmless_val_filtered),
        },
        "sanity_check_original_direction_reproduced": True,
        "baseline": baseline,
        "cosines": cosines,
        "evaluations": evaluations,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(directions, OUTPUT_DIR / "directions.pt")

    with (OUTPUT_DIR / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"Saved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
