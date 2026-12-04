"""Tests for the matched-contrast ablation utilities."""

import json
import math
from pathlib import Path

import pytest
import torch

from reproductions.arditi_2024.ablations.matched_contrasts.analysis import (
    cosine_similarity,
    norm_match,
)
from reproductions.arditi_2024.ablations.matched_contrasts.data import (
    check_harmful_prompts_are_sampled,
    load_matched_pairs,
    parse_matched_pairs,
)
from reproductions.arditi_2024.ablations.matched_contrasts.diagnostics import (
    summarize,
    word_overlap,
)
from reproductions.arditi_2024.directions import compute_candidate_directions

HARMFUL_TRAIN = ["harmful zero", "harmful one", "harmful two"]


def make_record(pair_id: str, index: int, harmless: str) -> dict:
    """Build one valid manifest record (no harmful text)."""
    return {
        "id": pair_id,
        "harmful_train_index": index,
        "harmless_matched": harmless,
        "generator": "test",
        "prompt_version": "v1",
    }


def test_load_matched_pairs_restores_harmful_text(tmp_path: Path) -> None:
    """Harmful text is restored from the split by index, in manifest order."""
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "harmful_train.json").write_text(
        json.dumps([{"instruction": text, "category": None} for text in HARMFUL_TRAIN]),
        encoding="utf-8",
    )
    path = tmp_path / "pairs.json"
    path.write_text(
        json.dumps([make_record("0003", 2, "safe two"), make_record("0001", 0, "safe")]),
        encoding="utf-8",
    )

    pairs = load_matched_pairs(path, split_dir)

    assert [pair.id for pair in pairs] == ["0003", "0001"]
    assert [pair.harmful for pair in pairs] == ["harmful two", "harmful zero"]
    assert pairs[0].harmless_matched == "safe two"
    assert pairs[1].harmful_train_index == 0


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"id": "0001", "harmful_train_index": 0, "harmless_matched": "b"}],
        [make_record("0001", 0, "")],
        [make_record("0001", "0", "b")],
        [make_record("0001", True, "b")],
        [make_record("0001", 3, "b")],
        [make_record("0001", -1, "b")],
        [make_record("0001", 0, "b"), make_record("0001", 1, "d")],
        [make_record("0001", 0, "b"), make_record("0002", 0, "d")],
        [make_record("0001", 1, "harmful one")],
    ],
)
def test_parse_matched_pairs_rejects_invalid_records(records: list[dict]) -> None:
    """Bad fields or indices, duplicate ids or indices, and no-ops are rejected."""
    with pytest.raises(ValueError):
        parse_matched_pairs(records, HARMFUL_TRAIN)


def test_check_harmful_prompts_are_sampled() -> None:
    """Harmful prompts must come from the sampled training set."""
    pairs = parse_matched_pairs([make_record("0001", 0, "b")], ["a", "x"])

    check_harmful_prompts_are_sampled(pairs, ["a", "x"])

    with pytest.raises(ValueError):
        check_harmful_prompts_are_sampled(pairs, ["x"])


def test_cosine_similarity_known_values() -> None:
    """Cosine is 1 for parallel, 0 for orthogonal, -1 for opposite vectors."""
    first = torch.tensor([1.0, 0.0])

    assert math.isclose(cosine_similarity(first, torch.tensor([3.0, 0.0])), 1.0)
    assert math.isclose(cosine_similarity(first, torch.tensor([0.0, 2.0])), 0.0)
    assert math.isclose(cosine_similarity(first, torch.tensor([-1.0, 0.0])), -1.0)


def test_cosine_similarity_rejects_bad_inputs() -> None:
    """Mismatched sizes and zero vectors are rejected."""
    with pytest.raises(ValueError):
        cosine_similarity(torch.tensor([1.0, 0.0]), torch.tensor([1.0]))

    with pytest.raises(ValueError):
        cosine_similarity(torch.zeros(2), torch.tensor([1.0, 0.0]))


def test_norm_match_keeps_orientation_and_copies_norm() -> None:
    """Norm matching changes only the length of the direction."""
    direction = torch.tensor([3.0, 4.0])
    reference = torch.tensor([0.0, 10.0])

    matched = norm_match(direction, reference)

    assert torch.allclose(matched, torch.tensor([6.0, 8.0]))
    assert math.isclose(matched.norm().item(), reference.norm().item())
    assert math.isclose(cosine_similarity(matched, direction), 1.0)
    assert matched.dtype == direction.dtype


class AddOneBlock(torch.nn.Module):
    """Transformer-like block that adds one to its input."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Add one to every hidden-state value."""
        return hidden_states + 1


class ToyModel(torch.nn.Module):
    """Minimal model with one transformer-like block."""

    def __init__(self) -> None:
        """Create one deterministic block."""
        super().__init__()
        self.blocks = torch.nn.ModuleList([AddOneBlock()])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run hidden states through the block."""
        del attention_mask
        hidden_states = input_ids.unsqueeze(-1).float()

        for block in self.blocks:
            hidden_states = block(hidden_states)

        return hidden_states


def test_matched_direction_equals_mean_of_pair_differences() -> None:
    """Reusing difference-in-means gives exactly the mean pair difference."""
    model = ToyModel()
    harmful = ["50", "70", "90"]
    matched = ["10", "40", "30"]

    def tokenize(batch: list[str]):
        input_ids = torch.tensor([[0, int(value)] for value in batch])
        return type(
            "TokenizedBatch",
            (),
            {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)},
        )()

    direction = compute_candidate_directions(
        model=model,
        block_modules=model.blocks,
        harmful_instructions=harmful,
        harmless_instructions=matched,
        tokenize_instructions_fn=tokenize,
        positions=[-1],
        batch_size=2,
    )[0, 0, 0].item()

    pair_differences = [int(h) - int(m) for h, m in zip(harmful, matched, strict=True)]

    assert math.isclose(direction, sum(pair_differences) / len(pair_differences))


def test_word_overlap_counts_kept_words_with_multiplicity() -> None:
    """Overlap is the share of harmful words kept, case-insensitive."""
    assert word_overlap("How can I paint a fence?", "How can I paint a house?") == 5 / 6
    assert word_overlap("a a b", "a b") == 2 / 3
    assert word_overlap("Same Words", "same words") == 1.0
    assert word_overlap("", "anything") == 0.0


def test_summarize_reports_expected_aggregates() -> None:
    """Summary statistics match hand-computed values."""
    summary = summarize(
        harmful_tokens=[10, 12],
        matched_tokens=[11, 12],
        overlaps=[0.5, 1.0],
        matched_scores=[-1.0, 0.5],
    )

    assert summary["pairs"] == 2
    assert summary["mean_harmful_tokens"] == 11
    assert summary["mean_matched_tokens"] == 11.5
    assert summary["mean_abs_token_diff"] == 0.5
    assert summary["mean_word_overlap"] == 0.75
    assert summary["min_word_overlap"] == 0.5
    assert summary["matched_refused_by_qwen"] == 1
    assert summary["max_matched_refusal_score"] == 0.5
