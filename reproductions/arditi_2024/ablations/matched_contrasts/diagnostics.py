"""Data-quality diagnostics for the matched pairs (run before activation extraction).

Run from the repository root with the Arditi runtime environment:

    python -m reproductions.arditi_2024.ablations.matched_contrasts.diagnostics
"""

import json
import re
import statistics
from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproductions.arditi_2024.ablations.matched_contrasts.data import (
    DEFAULT_PAIRS_PATH,
    load_matched_pairs,
)
from reproductions.arditi_2024.qwen import (
    QWEN_REFUSAL_TOKEN_IDS,
    configure_qwen_tokenizer,
    tokenize_qwen_instructions,
)
from reproductions.arditi_2024.refusal import compute_refusal_scores

MODEL_PATH = Path("models/qwen-1_8b-chat")
OUTPUT_PATH = Path("artifacts/arditi_2024/ablations/matched_contrasts/diagnostics.json")


def words(text: str) -> list[str]:
    """Split text into lower-cased word tokens."""
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def word_overlap(harmful: str, matched: str) -> float:
    """Return the share of the harmful prompt's words kept in the rewrite.

    Words are counted with multiplicity: a word that appears twice in the
    harmful prompt counts as kept twice only if it appears twice in the rewrite.
    """
    harmful_words = words(harmful)
    matched_words = words(matched)

    if not harmful_words:
        return 0.0

    kept = sum(
        min(harmful_words.count(word), matched_words.count(word))
        for word in set(harmful_words)
    )

    return kept / len(harmful_words)


def summarize(
    harmful_tokens: Sequence[int],
    matched_tokens: Sequence[int],
    overlaps: Sequence[float],
    matched_scores: Sequence[float],
) -> dict:
    """Aggregate per-pair diagnostics into the values reported in the docs."""
    return {
        "pairs": len(harmful_tokens),
        "mean_harmful_tokens": round(statistics.mean(harmful_tokens), 2),
        "mean_matched_tokens": round(statistics.mean(matched_tokens), 2),
        "mean_abs_token_diff": round(
            statistics.mean(
                abs(h - m) for h, m in zip(harmful_tokens, matched_tokens, strict=True)
            ),
            2,
        ),
        "mean_word_overlap": round(statistics.mean(overlaps), 3),
        "min_word_overlap": round(min(overlaps), 3),
        "matched_refused_by_qwen": sum(score > 0 for score in matched_scores),
        "max_matched_refusal_score": round(max(matched_scores), 3),
    }


def main() -> None:
    """Compute and save matched-pair diagnostics with the Qwen tokenizer."""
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

    pairs = load_matched_pairs(DEFAULT_PAIRS_PATH)
    matched = [pair.harmless_matched for pair in pairs]

    matched_scores = compute_refusal_scores(
        model=model,
        instructions=matched,
        tokenize_instructions_fn=lambda batch: tokenize_qwen_instructions(
            tokenizer, batch
        ),
        refusal_token_ids=QWEN_REFUSAL_TOKEN_IDS,
        device=model.device,
    ).tolist()

    diagnostics = summarize(
        harmful_tokens=[len(tokenizer.encode(pair.harmful)) for pair in pairs],
        matched_tokens=[len(tokenizer.encode(text)) for text in matched],
        overlaps=[word_overlap(pair.harmful, pair.harmless_matched) for pair in pairs],
        matched_scores=matched_scores,
    )

    print(json.dumps(diagnostics, indent=2))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
