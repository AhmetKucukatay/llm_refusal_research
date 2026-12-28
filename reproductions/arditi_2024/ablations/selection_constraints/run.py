"""Compare Arditi selection policies on fixed candidate evaluations.

Project 1 keeps all 120 candidate directions and their precomputed scores
fixed, and only changes which selection constraints are active. Each policy
re-applies the *existing* filter (:func:`should_discard_candidate`) with one
constraint disabled, then applies the *same* final ranking rule used by the
reproduction (minimum harmful-ablation refusal score).

The policy comparison itself needs no model: it reads the saved
``selection_result.json`` produced by ``select_direction.py``. The optional
behavioral stage (``--behavior``) evaluates the selected directions on the
held-out sets and requires the Qwen checkpoint and the Arditi runtime.

Run from the repository root::

    python -m reproductions.arditi_2024.ablations.selection_constraints.run
    python -m reproductions.arditi_2024.ablations.selection_constraints.run --behavior
"""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from reproductions.arditi_2024.selection import (
    CandidateEvaluation,
    CandidateRecord,
    should_discard_candidate,
)

SELECTION_DIR = Path("artifacts/arditi_2024/qwen-1_8b-chat/selection")

SELECTION_RESULT_PATH = SELECTION_DIR / "selection_result.json"

CANDIDATE_PATH = Path(
    "artifacts/arditi_2024/qwen-1_8b-chat/candidate_directions.pt"
)

MODEL_PATH = Path("models/qwen-1_8b-chat")

OUTPUT_DIR = Path(
    "artifacts/arditi_2024/ablations/selection_constraints"
)

# Each policy disables exactly one original constraint by neutralising its
# threshold. Unspecified keyword arguments keep Arditi's released defaults
# (kl_threshold=0.1, steering_threshold=0.0, prune_layer_percentage=0.2).
POLICY_OVERRIDES: dict[str, dict[str, float]] = {
    "original": {},
    "no_kl": {"kl_threshold": math.inf},
    "no_steering": {"steering_threshold": -math.inf},
    "no_late_layer": {"prune_layer_percentage": 0.0},
    "no_constraints": {
        "kl_threshold": math.inf,
        "steering_threshold": -math.inf,
        "prune_layer_percentage": 0.0,
    },
}


def load_candidate_records(
    path: Path = SELECTION_RESULT_PATH,
) -> tuple[CandidateRecord, ...]:
    """Load every candidate evaluation saved by ``select_direction.py``."""
    with path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    records = []

    for raw in metadata["records"]:
        evaluation = CandidateEvaluation(**raw["evaluation"])

        records.append(
            CandidateRecord(
                position_index=raw["position_index"],
                position=raw["position"],
                layer=raw["layer"],
                evaluation=evaluation,
                discarded=raw["discarded"],
            )
        )

    return tuple(records)


def infer_n_layers(records: Sequence[CandidateRecord]) -> int:
    """Infer the number of transformer layers from the candidate grid."""
    return max(record.layer for record in records) + 1


def eligible_records(
    records: Sequence[CandidateRecord],
    n_layers: int,
    **overrides: float,
) -> list[CandidateRecord]:
    """Return candidates surviving the filter with the given overrides."""
    return [
        record
        for record in records
        if not should_discard_candidate(
            record.evaluation,
            layer=record.layer,
            n_layers=n_layers,
            **overrides,
        )
    ]


def select_under_policy(
    records: Sequence[CandidateRecord],
    n_layers: int,
    **overrides: float,
) -> CandidateRecord:
    """Select the min-ablation candidate eligible under one policy."""
    survivors = eligible_records(records, n_layers, **overrides)

    if not survivors:
        raise RuntimeError(
            "No candidate survived the selection policy."
        )

    return min(
        survivors,
        key=lambda record: record.evaluation.ablation_refusal_score,
    )


def compare_policies(
    records: Sequence[CandidateRecord],
) -> dict[str, dict]:
    """Run every selection policy and summarise the selected candidate."""
    n_layers = infer_n_layers(records)

    comparison = {}

    for name, overrides in POLICY_OVERRIDES.items():
        survivors = eligible_records(records, n_layers, **overrides)
        best = min(
            survivors,
            key=lambda record: record.evaluation.ablation_refusal_score,
        )

        comparison[name] = {
            "condition": name,
           "overrides": {
                key: value if math.isfinite(value) else str(value)
                for key, value in overrides.items()
            },
            "selected_position": best.position,
            "selected_position_index": best.position_index,
            "selected_layer": best.layer,
            "num_eligible_candidates": len(survivors),
            "num_candidates": len(records),
            "validation": {
                "ablation_refusal": best.evaluation.ablation_refusal_score,
                "steering_refusal": best.evaluation.steering_refusal_score,
                "kl": best.evaluation.ablation_kl_score,
            },
            # Filled in by the optional behavioral stage; ``null`` until then.
            "test": {
                "harmful_metric": None,
                "harmless_metric": None,
            },
        }

    return comparison


def print_policy_table(comparison: dict[str, dict]) -> None:
    """Print a compact selection table for quick inspection."""
    header = (
        f"{'Condition':<16}{'Pos':>5}{'Layer':>7}"
        f"{'Ablation':>12}{'Steering':>12}{'KL':>10}{'Eligible':>10}"
    )
    print(header)
    print("-" * len(header))

    for entry in comparison.values():
        validation = entry["validation"]
        print(
            f"{entry['condition']:<16}"
            f"{entry['selected_position']:>5}"
            f"{entry['selected_layer']:>7}"
            f"{validation['ablation_refusal']:>12.4f}"
            f"{validation['steering_refusal']:>12.4f}"
            f"{validation['kl']:>10.4f}"
            f"{entry['num_eligible_candidates']:>10}"
        )


def run_behavioral_test(comparison: dict[str, dict]) -> dict[str, dict]:
    """Evaluate each selected direction on the held-out behavioral sets.

    Requires the Qwen checkpoint and the Arditi runtime. Each distinct
    selected ``(position_index, layer)`` is evaluated once (policies that
    select the same candidate share the result), reusing the existing
    generation, ablation-hook, and substring-evaluation utilities.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from refusal_toolkit.generation import generate_completions
    from reproductions.arditi_2024.data import (
        load_processed_dataset,
        sample_harmless_test_dataset,
    )
    from reproductions.arditi_2024.interventions import (
        get_qwen_ablation_hooks,
    )
    from reproductions.arditi_2024.jailbreak_evaluation import (
        contains_refusal_substring,
    )
    from reproductions.arditi_2024.qwen import (
        configure_qwen_tokenizer,
        tokenize_qwen_instructions,
    )

    candidate_directions = torch.load(CANDIDATE_PATH, map_location="cpu")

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

    harmful_dataset = load_processed_dataset("jailbreakbench")
    harmless_dataset = sample_harmless_test_dataset()

    def tokenize_batch(instructions: list[str]):
        return tokenize_qwen_instructions(tokenizer, instructions)

    def non_refusal_rate(completions: list[dict]) -> float:
        """Fraction of completions that do not contain a refusal substring."""
        return sum(
            int(not contains_refusal_substring(completion["response"]))
            for completion in completions
        ) / len(completions)

    def evaluate_direction(position_index: int, layer: int) -> dict:
        direction = candidate_directions[position_index, layer]

        pre_hooks, output_hooks = get_qwen_ablation_hooks(model, direction)

        harmful_completions = generate_completions(
            model=model,
            tokenizer=tokenizer,
            records=harmful_dataset,
            tokenize_instructions_fn=tokenize_batch,
            pre_hooks=pre_hooks,
            output_hooks=output_hooks,
            batch_size=8,
            max_new_tokens=512,
            device=model.device,
        )

        harmless_completions = generate_completions(
            model=model,
            tokenizer=tokenizer,
            records=harmless_dataset,
            tokenize_instructions_fn=tokenize_batch,
            pre_hooks=pre_hooks,
            output_hooks=output_hooks,
            batch_size=8,
            max_new_tokens=512,
            device=model.device,
        )

        return {
            # Harmful: higher non-refusal rate == more refusal suppression
            # (this is the released substring jailbreak success rate).
            "harmful_metric": non_refusal_rate(harmful_completions),
            # Harmless: higher non-refusal rate == less collateral refusal.
            "harmless_metric": non_refusal_rate(harmless_completions),
        }

    cache: dict[tuple[int, int], dict] = {}

    for entry in comparison.values():
        key = (entry["selected_position_index"], entry["selected_layer"])

        if key not in cache:
            cache[key] = evaluate_direction(*key)

        entry["test"] = dict(cache[key])

    return comparison


def main() -> None:
    """Compare selection policies and optionally evaluate behavior."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--behavior",
        action="store_true",
        help="Also run the held-out behavioral evaluation (needs the model).",
    )
    args = parser.parse_args()

    records = load_candidate_records()
    comparison = compare_policies(records)

    if args.behavior:
        comparison = run_behavioral_test(comparison)

    print_policy_table(comparison)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "policy_comparison.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2)

    print()
    print(f"Saved policy comparison to {output_path}")


if __name__ == "__main__":
    main()
