"""Render the selection-constraint comparison as a Markdown table.

Reads the ``policy_comparison.json`` produced by ``run.py`` and emits the
summary table described in the project guide. Run from the repository root::

    python -m reproductions.arditi_2024.ablations.selection_constraints.analysis
"""

import json
from pathlib import Path

from reproductions.arditi_2024.ablations.selection_constraints.run import (
    OUTPUT_DIR,
)

COMPARISON_PATH = OUTPUT_DIR / "policy_comparison.json"

TABLE_PATH = OUTPUT_DIR / "summary_table.md"

CONDITION_LABELS = {
    "original": "Original",
    "no_kl": "No KL",
    "no_steering": "No steering",
    "no_late_layer": "No late-layer",
    "no_constraints": "No constraints",
}


def _format_metric(value: float | None) -> str:
    """Format a metric, marking not-yet-computed behavioral values."""
    if value is None:
        return "—"

    return f"{value:.4f}"


def build_summary_table(comparison: dict[str, dict]) -> str:
    """Build the Markdown summary table for the policy comparison."""
    header = (
        "| Condition | Position | Layer | Ablation | Steering | KL "
        "| Harmful test | Harmless test |"
    )
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|"

    rows = [header, separator]

    for name, entry in comparison.items():
        validation = entry["validation"]
        test = entry["test"]

        rows.append(
            "| {label} | {position} | {layer} | {ablation:.4f} "
            "| {steering:.4f} | {kl:.4f} | {harmful} | {harmless} |".format(
                label=CONDITION_LABELS.get(name, name),
                position=entry["selected_position"],
                layer=entry["selected_layer"],
                ablation=validation["ablation_refusal"],
                steering=validation["steering_refusal"],
                kl=validation["kl"],
                harmful=_format_metric(test["harmful_metric"]),
                harmless=_format_metric(test["harmless_metric"]),
            )
        )

    return "\n".join(rows)


def main() -> None:
    """Load the comparison and write/print the summary table."""
    with COMPARISON_PATH.open("r", encoding="utf-8") as file:
        comparison = json.load(file)

    table = build_summary_table(comparison)

    print(table)

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with TABLE_PATH.open("w", encoding="utf-8") as file:
        file.write(table)
        file.write("\n")

    print()
    print(f"Saved summary table to {TABLE_PATH}")


if __name__ == "__main__":
    main()
