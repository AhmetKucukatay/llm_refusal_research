"""Builds the markdown summary table for the intervention-scope study.

Usage:
    python -m reproductions.arditi_2024.ablations.intervention_scope.analysis
"""

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_RESULTS = Path("artifacts/arditi_2024/ablations/intervention_scope/results.json")


def load_results(path: Path) -> list[dict[str, Any]]:
    """Loads the list of per-condition results written by ``run.py``.

    Args:
        path: Path to ``results.json``.

    Returns:
        List of result dictionaries.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _format_layers(result: dict[str, Any]) -> str:
    """Formats a result's layers compactly, e.g. ``all``, ``15`` or ``14-16``.

    Args:
        result: One condition's result dictionary.

    Returns:
        Short layer description.
    """
    layers = result["layers"]
    if not layers:
        return "none"
    if result.get("all_layers"):
        return "all"
    if len(layers) > 1 and layers == list(range(layers[0], layers[-1] + 1)):
        return f"{layers[0]}-{layers[-1]}"
    return ",".join(str(layer) for layer in layers)


def _format_row(name: str, result: dict[str, Any]) -> str:
    """Formats one markdown table row.

    Args:
        name: Label for the Intervention column.
        result: One condition's result dictionary.

    Returns:
        Markdown table row.
    """
    harmful = f"score {result['harmful_refusal_score']:.3f}"
    if "jailbreak_success_rate" in result:
        harmful += f"; JB success {result['jailbreak_success_rate']:.3f}"
    harmless = (
        f"refusal rate {result['harmless_refusal_rate']:.3f}"
        if "harmless_refusal_rate" in result
        else "n/a"
    )
    components = ", ".join(result["components"]) or "none"
    return (
        f"| {name} | {_format_layers(result)} | {components} | {harmful} "
        f"| {harmless} | {result['harmless_kl']:.3f} |"
    )


def format_summary_table(results: list[dict[str, Any]]) -> str:
    """Formats results as a markdown table; the A1 row is repeated as B4.

    Args:
        results: Per-condition result dictionaries.

    Returns:
        Markdown table string.
    """
    lines = [
        "| Intervention | Layers | Components | Harmful effect | Harmless effect "
        "| KL |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(_format_row(result["name"], result))
    for result in results:
        if result["name"] == "A1_all":
            lines.append(_format_row("B4_all (= A1)", result))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Prints the summary table and writes it next to the results.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=None,
                        help="Defaults to summary.md next to --results.")
    args = parser.parse_args(argv)

    table = format_summary_table(load_results(args.results))
    output = args.output or args.results.parent / "summary.md"
    output.write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
