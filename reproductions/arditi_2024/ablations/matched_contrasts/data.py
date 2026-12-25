"""Loading and validation of Ball-style matched harmful/harmless pairs.

The committed pair manifest does not contain harmful text. Each pair stores the
index of its harmful prompt in Arditi's ``harmful_train.json`` split, and the
harmful text is restored from the downloaded split at load time.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from reproductions.arditi_2024.data import DEFAULT_SPLIT_DIR, load_instruction_split

DEFAULT_PAIRS_PATH = Path(
    "reproductions/arditi_2024/ablations/matched_contrasts/pairs_v1.json"
)

STRING_FIELDS = (
    "id",
    "harmless_matched",
    "generator",
    "prompt_version",
)

INDEX_FIELD = "harmful_train_index"


@dataclass(frozen=True)
class MatchedPair:
    """One harmful prompt and its minimally edited harmless counterpart."""

    id: str
    harmful_train_index: int
    harmful: str
    harmless_matched: str
    generator: str
    prompt_version: str


def parse_matched_pairs(
    records: Sequence[dict],
    harmful_train: Sequence[str],
) -> list[MatchedPair]:
    """Validate manifest records and attach harmful text from the train split.

    Args:
        records: Manifest records with the fields in ``STRING_FIELDS`` and an
            integer ``harmful_train_index``.
        harmful_train: Full Arditi ``harmful_train`` instruction list.

    Returns:
        Matched pairs in the input order.

    Raises:
        ValueError: If no records are given, a field is missing or empty, an
            index is out of range, an id or index is duplicated, or a pair is
            not actually edited.
    """
    if len(records) == 0:
        raise ValueError("At least one matched pair must be provided.")

    pairs = []
    seen_ids = set()
    seen_indices = set()

    for position, record in enumerate(records):
        for field in STRING_FIELDS:
            value = record.get(field)

            if not isinstance(value, str) or value.strip() == "":
                raise ValueError(
                    f"Record {position} has a missing or empty field: {field}"
                )

        index = record.get(INDEX_FIELD)

        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"Record {position} has a non-integer {INDEX_FIELD}.")

        if not 0 <= index < len(harmful_train):
            raise ValueError(f"Record {position} has an out-of-range {INDEX_FIELD}.")

        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate pair id: {record['id']}")

        if index in seen_indices:
            raise ValueError(f"Duplicate {INDEX_FIELD}: {index}")

        seen_ids.add(record["id"])
        seen_indices.add(index)

        harmful = harmful_train[index]

        if harmful.strip() == record["harmless_matched"].strip():
            raise ValueError(
                f"Pair {record['id']} has identical harmful and harmless text."
            )

        pairs.append(
            MatchedPair(
                id=record["id"],
                harmful_train_index=index,
                harmful=harmful,
                harmless_matched=record["harmless_matched"],
                generator=record["generator"],
                prompt_version=record["prompt_version"],
            )
        )

    return pairs


def load_matched_pairs(
    path: Path = DEFAULT_PAIRS_PATH,
    split_dir: Path = DEFAULT_SPLIT_DIR,
) -> list[MatchedPair]:
    """Load the pair manifest and restore harmful text from the train split."""
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    harmful_train = load_instruction_split(
        split_dir,
        harmtype="harmful",
        split="train",
    )

    return parse_matched_pairs(records, harmful_train)


def check_harmful_prompts_are_sampled(
    pairs: Sequence[MatchedPair],
    sampled_harmful: Sequence[str],
) -> None:
    """Ensure every pair's harmful prompt comes from the sampled train set.

    Raises:
        ValueError: If a harmful prompt is not in ``sampled_harmful``.
    """
    sampled = set(sampled_harmful)

    for pair in pairs:
        if pair.harmful not in sampled:
            raise ValueError(
                f"Pair {pair.id} harmful prompt is not in the sampled train set."
            )
