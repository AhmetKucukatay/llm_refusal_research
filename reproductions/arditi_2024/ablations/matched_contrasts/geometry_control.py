"""Geometry verification and equal-count control for matched contrasts."""

import json
import random
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproductions.arditi_2024.ablations.matched_contrasts.analysis import (
    cosine_similarity,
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

MODEL_PATH = Path("models/qwen-1_8b-chat")

SELECTED_DIRECTION_PATH = Path(
    "artifacts/arditi_2024/qwen-1_8b-chat/selection/selected_direction.pt"
)

OUTPUT_DIR = Path(
    "artifacts/arditi_2024/ablations/matched_contrasts"
)

REFERENCE_RESULTS_PATH = (
    Path(__file__).parent / "results_v1.json"
)

POSITION = -2
LAYER = 15
BATCH_SIZE = 32

CONTROL_SEEDS = [42, 43, 44, 45, 46]


def sample_subset_indices(
    population_size: int,
    sample_size: int,
    seed: int,
) -> list[int]:
    """Sample unique indices reproducibly without replacement."""
    rng = random.Random(seed)
    return sorted(
        rng.sample(range(population_size), sample_size)
    )


def summarize_values(values: list[float]) -> dict[str, float]:
    """Compute descriptive statistics for repeated measurements."""
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    """Verify direction geometry and evaluate equal-count controls."""
    # --------------------------------------------------
    # 1. Model and tokenizer loading
    # --------------------------------------------------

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

    print(f"Model device: {model.device}")

    # --------------------------------------------------
    # 2. Existing helper functions
    # --------------------------------------------------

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

    def direction_at_site(
        harmful: list[str],
        harmless: list[str],
    ) -> torch.Tensor:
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

    # --------------------------------------------------
    # 3. Load and filter the original training data
    # --------------------------------------------------

    harmful_train, harmless_train, _, _ = sample_direction_datasets()

    harmful_train_filtered = filter_instructions_by_refusal(
        harmful_train,
        refusal_scores(harmful_train),
        keep_refusals=True,
    )

    harmless_train_filtered = filter_instructions_by_refusal(
        harmless_train,
        refusal_scores(harmless_train),
        keep_refusals=False,
    )

    # --------------------------------------------------
    # 4. Load and verify the matched dataset
    # --------------------------------------------------

    pairs = load_matched_pairs(DEFAULT_PAIRS_PATH)

    check_harmful_prompts_are_sampled(
        pairs,
        harmful_train,
    )

    pair_harmful_scores = refusal_scores(
        [pair.harmful for pair in pairs]
    )

    pair_matched_scores = refusal_scores(
        [pair.harmless_matched for pair in pairs]
    )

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

    harmful_shared = [
        pair.harmful for pair in kept_pairs
    ]

    harmless_matched = [
        pair.harmless_matched for pair in kept_pairs
    ]

    with REFERENCE_RESULTS_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        reference_results = json.load(file)

    counts = {
        "harmful_train_filtered": len(harmful_train_filtered),
        "harmless_train_filtered": len(harmless_train_filtered),
        "matched_pairs_loaded": len(pairs),
        "matched_pairs_kept": len(kept_pairs),
    }

    print("\nDataset counts:")

    for name, value in counts.items():
        print(f"{name}: {value}")

        if value != reference_results["counts"][name]:
            raise RuntimeError(
                f"Dataset count mismatch: {name}"
            )

    kept_pair_ids = [pair.id for pair in kept_pairs]

    if kept_pair_ids != reference_results["matched_pair_ids_kept"]:
        raise RuntimeError("Matched pair IDs do not match reference.")

    # --------------------------------------------------
    # 5. Recompute the original Arditi direction
    # --------------------------------------------------

    print("\nRecomputing original Arditi direction...")

    selected_direction = torch.load(
        SELECTED_DIRECTION_PATH,
        map_location="cpu",
    )

    r_original = direction_at_site(
        harmful_train_filtered,
        harmless_train_filtered,
    )

    if not torch.allclose(
        r_original,
        selected_direction.to(r_original),
    ):
        raise RuntimeError(
            "Recomputed Arditi direction does not match artifact."
        )

    print("Original direction sanity check: PASSED")

    # --------------------------------------------------
    # 6. Recompute Conditions A and B
    # --------------------------------------------------

    print("\nComputing Condition A...")

    r_arditi = direction_at_site(
        harmful_shared,
        harmless_train_filtered,
    )

    print("Computing Condition B...")

    r_matched = direction_at_site(
        harmful_shared,
        harmless_matched,
    )

    cosines = {
        "arditi_shared_vs_matched": cosine_similarity(
            r_arditi, r_matched
        ),
        "original_vs_arditi_shared": cosine_similarity(
            r_original, r_arditi
        ),
        "original_vs_matched": cosine_similarity(
            r_original, r_matched
        ),
    }

    # --------------------------------------------------
    # 7. Independent geometric verification
    # --------------------------------------------------

    verification = {}

    print("\nOriginal geometric comparison:")

    for name, value in cosines.items():
        reference_value = reference_results["cosines"][name]

        verification[name] = {
            "reference": reference_value,
            "recomputed": value,
            "absolute_difference": abs(value - reference_value),
        }

        print(
            f"{name}: "
            f"reference={reference_value:.6f}, "
            f"recomputed={value:.6f}, "
            f"diff={abs(value - reference_value):.8f}"
        )

    # --------------------------------------------------
    # 8. Equal-count control
    # --------------------------------------------------

    control_results = []

    n_control = len(harmless_matched)

    print("\nRunning equal-count controls...")

    for seed in CONTROL_SEEDS:
        print(f"\nControl seed: {seed}")

        indices = sample_subset_indices(
            population_size=len(harmless_train_filtered),
            sample_size=n_control,
            seed=seed,
        )

        harmless_control = [
            harmless_train_filtered[index]
            for index in indices
        ]

        r_control = direction_at_site(
            harmful_shared,
            harmless_control,
        )

        result = {
            "seed": seed,
            "n_harmful": len(harmful_shared),
            "n_harmless": len(harmless_control),
            "filtered_alpaca_indices": indices,
            "cosine_vs_arditi_shared": cosine_similarity(
                r_control, r_arditi
            ),
            "cosine_vs_matched": cosine_similarity(
                r_control, r_matched
            ),
            "norm": r_control.to(torch.float64).norm().item(),
        }

        control_results.append(result)

        print(
            "Cosine vs. Arditi shared: "
            f"{result['cosine_vs_arditi_shared']:.6f}"
        )

        print(
            "Cosine vs. Matched: "
            f"{result['cosine_vs_matched']:.6f}"
        )

    # --------------------------------------------------
    # 9. Aggregate equal-count results
    # --------------------------------------------------

    summary = {}

    for metric in [
        "cosine_vs_arditi_shared",
        "cosine_vs_matched",
        "norm",
    ]:
        values = [
            result[metric]
            for result in control_results
        ]

        summary[metric] = summarize_values(values)

    print("\nEqual-count control summary:")

    for name, values in summary.items():
        print(
            f"{name}: "
            f"{values['mean']:.6f} "
            f"+/- {values['std']:.6f}"
        )

    # --------------------------------------------------
    # 10. Save results
    # --------------------------------------------------

    results = {
        "config": {
            "model": MODEL_PATH.as_posix(),
            "position": POSITION,
            "layer": LAYER,
            "batch_size": BATCH_SIZE,
            "control_seeds": CONTROL_SEEDS,
            "torch_version": torch.__version__,
        },
        "counts": counts,
        "matched_pair_ids_kept": kept_pair_ids,
        "sanity_check_original_direction_reproduced": True,
        "original_cosines": cosines,
        "verification": verification,
        "equal_count_controls": control_results,
        "equal_count_summary": summary,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / "geometry_control.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            allow_nan=False,
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
