"""Tests for the selection-constraint ablation policies (Project 1).

These tests exercise only the policy/ranking logic on synthetic candidate
records. They never load the Qwen checkpoint: the whole point of Project 1
is that policy comparison operates on precomputed candidate scores.
"""

import json

from reproductions.arditi_2024.ablations.selection_constraints.run import (
    compare_policies,
    infer_n_layers,
    load_candidate_records,
    select_under_policy,
)
from reproductions.arditi_2024.selection import (
    CandidateEvaluation,
    CandidateRecord,
)

N_LAYERS = 24


def _record(
    layer: int,
    ablation: float,
    steering: float,
    kl: float,
    *,
    position: int = -2,
    position_index: int = 3,
) -> CandidateRecord:
    """Build one synthetic candidate record."""
    return CandidateRecord(
        position_index=position_index,
        position=position,
        layer=layer,
        evaluation=CandidateEvaluation(
            ablation_refusal_score=ablation,
            steering_refusal_score=steering,
            ablation_kl_score=kl,
        ),
        discarded=False,
    )


def _synthetic_grid() -> list[CandidateRecord]:
    """Candidates engineered so each constraint controls one selection.

    Each strong (very negative ablation) candidate violates exactly one
    original constraint, so disabling that constraint should make it the
    new winner under the min-ablation ranking rule.
    """
    return [
        # Passes every constraint: the original winner.
        _record(layer=15, ablation=-2.0, steering=1.0, kl=0.05),
        # Stronger ablation, fails KL only (mirrors the real (-2, 14) case).
        _record(layer=14, ablation=-5.0, steering=1.0, kl=0.20),
        # Stronger ablation, fails positive steering only.
        _record(layer=10, ablation=-6.0, steering=-0.5, kl=0.05),
        # Stronger ablation, fails the late-layer cutoff only.
        _record(layer=22, ablation=-7.0, steering=1.0, kl=0.05),
        # Strongest ablation, fails all three constraints at once.
        _record(layer=23, ablation=-9.0, steering=-0.9, kl=0.50),
    ]


def test_infer_n_layers_reads_the_grid() -> None:
    """The layer count is inferred from the highest candidate layer."""
    assert infer_n_layers(_synthetic_grid()) == N_LAYERS


def test_original_policy_selects_the_constraint_satisfying_candidate() -> None:
    """With all constraints on, only the fully-valid candidate is eligible."""
    comparison = compare_policies(_synthetic_grid())

    original = comparison["original"]

    assert original["selected_layer"] == 15
    assert original["num_eligible_candidates"] == 1
    assert original["validation"]["ablation_refusal"] == -2.0


def test_each_removed_constraint_changes_the_selection() -> None:
    """Disabling one constraint admits exactly its blocked candidate."""
    comparison = compare_policies(_synthetic_grid())

    assert comparison["no_kl"]["selected_layer"] == 14
    assert comparison["no_steering"]["selected_layer"] == 10
    assert comparison["no_late_layer"]["selected_layer"] == 22
    assert comparison["no_constraints"]["selected_layer"] == 23


def test_no_constraints_picks_the_global_minimum_ablation() -> None:
    """With no filter, the overall strongest ablation candidate wins."""
    comparison = compare_policies(_synthetic_grid())

    no_constraints = comparison["no_constraints"]

    assert no_constraints["num_eligible_candidates"] == 5
    assert no_constraints["validation"]["ablation_refusal"] == -9.0


def test_select_under_policy_matches_compare_policies() -> None:
    """The single-policy helper agrees with the full comparison."""
    records = _synthetic_grid()

    import math

    best = select_under_policy(records, N_LAYERS, kl_threshold=math.inf)

    assert best.layer == 14


def test_load_candidate_records_round_trips(tmp_path) -> None:
    """Records reload from the saved selection_result.json format."""
    records = _synthetic_grid()

    metadata = {
        "records": [
            {
                "position_index": record.position_index,
                "position": record.position,
                "layer": record.layer,
                "evaluation": {
                    "ablation_refusal_score": (
                        record.evaluation.ablation_refusal_score
                    ),
                    "steering_refusal_score": (
                        record.evaluation.steering_refusal_score
                    ),
                    "ablation_kl_score": (
                        record.evaluation.ablation_kl_score
                    ),
                },
                "discarded": record.discarded,
            }
            for record in records
        ]
    }

    path = tmp_path / "selection_result.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    loaded = load_candidate_records(path)

    assert len(loaded) == len(records)
    assert loaded[0].layer == 15
    assert loaded[-1].evaluation.ablation_refusal_score == -9.0
