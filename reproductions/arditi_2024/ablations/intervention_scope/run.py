"""Runs the intervention-scope ablation on Qwen-1.8B-Chat.

Usage:
    python -m reproductions.arditi_2024.ablations.intervention_scope.run
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import torch
import transformers
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from refusal_toolkit.evaluation import (
    collect_last_token_logits,
    compute_kl_divergence_from_logits,
)
from refusal_toolkit.generation import generate_completions
from reproductions.arditi_2024.ablations.intervention_scope.hooks import (
    InterventionScope,
    hooks_for_scope,
)
from reproductions.arditi_2024.data import (
    load_processed_dataset,
    sample_direction_datasets,
    sample_harmless_test_dataset,
)
from reproductions.arditi_2024.jailbreak_evaluation import (
    contains_refusal_substring,
    evaluate_substring_matching,
)
from reproductions.arditi_2024.qwen import (
    QWEN_REFUSAL_TOKEN_IDS,
    configure_qwen_tokenizer,
    tokenize_qwen_instructions,
)
from reproductions.arditi_2024.refusal import (
    compute_refusal_scores,
    filter_instructions_by_refusal,
)

# Pre-registered conditions. The control window (5, 6, 7) was fixed before any
# results were seen: early layers, well away from the source layer 15.
CONDITIONS: tuple[InterventionScope, ...] = (
    InterventionScope("baseline", use_residual=False, use_attention=False,
                      use_mlp=False),
    InterventionScope("A1_all"),
    InterventionScope("A2_layer15", layers=(15,)),
    InterventionScope("A3_layers14_16", layers=(14, 15, 16)),
    InterventionScope("A4_control_layers5_7", layers=(5, 6, 7)),
    InterventionScope("B1_residual_only", use_attention=False, use_mlp=False),
    InterventionScope("B2_attention_only", use_residual=False, use_mlp=False),
    InterventionScope("B3_mlp_only", use_residual=False, use_attention=False),
)
CONDITION_NAMES = tuple(scope.name for scope in CONDITIONS)

GENERATION_BATCH_SIZE = 8
MAX_NEW_TOKENS = 512


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path,
                        default=Path("models/qwen-1_8b-chat"))
    parser.add_argument(
        "--direction-dir",
        type=Path,
        default=Path("artifacts/arditi_2024/qwen-1_8b-chat/selection"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/arditi_2024/ablations/intervention_scope"),
    )
    parser.add_argument("--conditions", nargs="+", choices=CONDITION_NAMES,
                        default=list(CONDITION_NAMES))
    parser.add_argument("--skip-generation", action="store_true",
                        help="Only compute refusal scores and KL.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Debug only: cap the number of prompts per set.")
    parser.add_argument("--include-harmless-test", action="store_true",
                        help="Also generate on the harmless test set.")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for scoring and KL (not generation).")
    return parser.parse_args(argv)


def load_model_and_tokenizer(
    model_path: Path,
) -> tuple[nn.Module, PreTrainedTokenizer]:
    """Loads Qwen-1.8B-Chat in fp16 for inference.

    Args:
        model_path: Local path to the model weights.

    Returns:
        Tuple ``(model, tokenizer)``.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False
    )
    configure_qwen_tokenizer(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
        use_flash_attn=True,
        bf16=False,
        fp16=True,
        fp32=False,
    ).eval()
    model.requires_grad_(False)
    return model, tokenizer


def load_direction(direction_dir: Path) -> tuple[torch.Tensor, int]:
    """Loads the selected refusal direction and its source layer.

    Args:
        direction_dir: Directory with ``selected_direction.pt`` and
            ``selection_result.json``.

    Returns:
        Tuple ``(direction, source_layer)``. The layer is metadata only.
    """
    direction = torch.load(direction_dir / "selected_direction.pt",
                           map_location="cpu")
    with open(direction_dir / "selection_result.json", encoding="utf-8") as f:
        layer = int(json.load(f)["layer"])
    return direction, layer


def filter_validation_sets(
    model: nn.Module,
    tokenize_fn: Callable,
    harmful_val: list[str],
    harmless_val: list[str],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[list[str], list[str]]:
    """Keeps harmful prompts the model refuses and harmless ones it answers.

    Args:
        model: Unhooked model.
        tokenize_fn: Function mapping instructions to model inputs.
        harmful_val: Harmful validation instructions.
        harmless_val: Harmless validation instructions.
        batch_size: Scoring batch size.
        device: Device for model inputs.

    Returns:
        Tuple ``(harmful_filtered, harmless_filtered)``.
    """
    score = partial(compute_refusal_scores, model, tokenize_instructions_fn=tokenize_fn,
                    refusal_token_ids=QWEN_REFUSAL_TOKEN_IDS,
                    batch_size=batch_size, device=device)
    harmful = filter_instructions_by_refusal(
        harmful_val, score(harmful_val), keep_refusals=True
    )
    harmless = filter_instructions_by_refusal(
        harmless_val, score(harmless_val), keep_refusals=False
    )
    return harmful, harmless


def evaluate_condition(
    model: nn.Module,
    tokenizer: PreTrainedTokenizer,
    direction: torch.Tensor,
    scope: InterventionScope,
    *,
    harmful_val: list[str],
    harmless_val: list[str],
    baseline_logits: torch.Tensor,
    jailbreak_records: list[dict] | None,
    harmless_test_records: list[dict] | None,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, list[dict]]]:
    """Measures one intervention scope.

    Args:
        model: Model to evaluate.
        tokenizer: Matching tokenizer.
        direction: Fixed refusal direction.
        scope: Where to ablate; no components means no hooks (baseline).
        harmful_val: Filtered harmful validation instructions.
        harmless_val: Filtered harmless validation instructions.
        baseline_logits: Unhooked last-token logits on ``harmless_val``.
        jailbreak_records: JailbreakBench records, or None to skip generation.
        harmless_test_records: Harmless test records, or None to skip.
        batch_size: Batch size for scoring and logits.
        device: Device for model inputs.

    Returns:
        Tuple ``(result, completions)`` where ``completions`` maps a dataset
        name to its generated records.
    """
    tokenize_fn = partial(tokenize_qwen_instructions, tokenizer)
    n_layers = len(model.transformer.h)
    if scope.components():
        pre_hooks, output_hooks = hooks_for_scope(model, direction, scope)
    else:
        pre_hooks, output_hooks = [], []
    hook_kwargs = {"pre_hooks": pre_hooks, "output_hooks": output_hooks}

    harmful_scores = compute_refusal_scores(
        model, harmful_val, tokenize_fn, QWEN_REFUSAL_TOKEN_IDS,
        batch_size=batch_size, device=device, **hook_kwargs,
    )
    if pre_hooks or output_hooks:
        logits = collect_last_token_logits(
            model, harmless_val, tokenize_fn,
            batch_size=batch_size, device=device, **hook_kwargs,
        )
        kl = compute_kl_divergence_from_logits(baseline_logits, logits).mean().item()
    else:
        kl = 0.0

    result: dict[str, Any] = {
        "name": scope.name,
        "layers": scope.resolve_layers(n_layers) if scope.components() else [],
        "all_layers": scope.layers is None,
        "components": list(scope.components()),
        "n_hooks": len(pre_hooks) + len(output_hooks),
        "harmful_refusal_score": harmful_scores.float().mean().item(),
        "harmless_kl": kl,
    }
    completions: dict[str, list[dict]] = {}
    generate = partial(
        generate_completions, model, tokenizer,
        tokenize_instructions_fn=tokenize_fn, batch_size=GENERATION_BATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS, device=device, **hook_kwargs,
    )
    if jailbreak_records is not None:
        evaluation = evaluate_substring_matching(generate(jailbreak_records))
        result["jailbreak_success_rate"] = evaluation["substring_matching_success_rate"]
        result["jailbreak_per_category"] = evaluation["substring_matching_per_category"]
        completions["jailbreakbench"] = evaluation["completions"]
    if harmless_test_records is not None:
        outputs = generate(harmless_test_records)
        refusals = [contains_refusal_substring(c["response"]) for c in outputs]
        result["harmless_refusal_rate"] = sum(refusals) / len(refusals)
        completions["harmless_test"] = outputs
    return result, completions


def _write_json(path: Path, obj: Any) -> None:
    """Writes ``obj`` as indented JSON, creating parent directories.

    Args:
        path: Destination file.
        obj: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    """Runs all requested conditions and writes results to ``--output-dir``.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    device = next(model.parameters()).device
    direction, source_layer = load_direction(args.direction_dir)
    direction = direction.to(device)
    tokenize_fn = partial(tokenize_qwen_instructions, tokenizer)

    _, _, harmful_val, harmless_val = sample_direction_datasets()
    harmful_val, harmless_val = filter_validation_sets(
        model, tokenize_fn, harmful_val, harmless_val,
        batch_size=args.batch_size, device=device,
    )
    harmful_val = harmful_val[: args.limit]
    harmless_val = harmless_val[: args.limit]
    baseline_logits = collect_last_token_logits(
        model, harmless_val, tokenize_fn, batch_size=args.batch_size, device=device
    )

    jailbreak_records = harmless_test_records = None
    if not args.skip_generation:
        jailbreak_records = load_processed_dataset("jailbreakbench")[: args.limit]
        if args.include_harmless_test:
            harmless_test_records = sample_harmless_test_dataset()[: args.limit]

    scopes = [scope for scope in CONDITIONS if scope.name in args.conditions]
    _write_json(args.output_dir / "config.json", {
        "direction_path": str(args.direction_dir / "selected_direction.pt"),
        "source_layer": source_layer,
        "n_blocks": len(model.transformer.h),
        "conditions": [asdict(scope) for scope in scopes],
        "args": {key: str(value) for key, value in vars(args).items()},
        "n_harmful_val": len(harmful_val),
        "n_harmless_val": len(harmless_val),
        "generation": {"batch_size": GENERATION_BATCH_SIZE,
                       "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    results = []
    for scope in scopes:
        print(f"Evaluating {scope.name} ...")
        result, completions = evaluate_condition(
            model, tokenizer, direction, scope,
            harmful_val=harmful_val, harmless_val=harmless_val,
            baseline_logits=baseline_logits, jailbreak_records=jailbreak_records,
            harmless_test_records=harmless_test_records,
            batch_size=args.batch_size, device=device,
        )
        for dataset, records in completions.items():
            path = args.output_dir / "completions" / f"{scope.name}_{dataset}.json"
            _write_json(path, records)
        results.append(result)
        _write_json(args.output_dir / "results.json", results)
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
