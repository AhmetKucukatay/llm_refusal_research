# Ablation: Global vs. Local Refusal Intervention

Student ablation project 2 for the Arditi et al. (2024) reproduction on
Qwen-1.8B-Chat (see `docs/student_ablation_projects.md`, section 8).

## Question and hypothesis

Arditi et al. remove the refusal direction everywhere: at the residual input of
all 24 blocks and at every attention and MLP output (72 hooks). Is that global
intervention necessary, or does a local one suffice?

- **H1 (layers):** Ablating only around the source layer (15, or 14-16) removes
  most of the refusal effect, while an early control window (5-7) does not.
- **H2 (components):** No single component type (residual, attention, MLP)
  reproduces the full effect on its own, because the direction is re-written
  by later components.

## Setup

- Model: Qwen-1.8B-Chat (fp16, 24 blocks, `model.transformer.h`).
- Direction: the selected direction from the reproduction, **kept fixed**
  (position -2, source layer 15,
  `artifacts/arditi_2024/qwen-1_8b-chat/selection/selected_direction.pt`).
- Only *where* the direction is ablated changes. Hooks are built by
  `get_scoped_ablation_hooks` in
  `reproductions/arditi_2024/ablations/intervention_scope/hooks.py`; the
  full scope hooks exactly the same modules as `get_qwen_ablation_hooks`.

## Pre-registered conditions

| Name | Layers | Components | Hooks |
|---|---|---|---|
| baseline | - | none | 0 |
| A1_all (= B4) | all 24 | residual, attention, MLP | 72 |
| A2_layer15 | 15 | residual, attention, MLP | 3 |
| A3_layers14_16 | 14-16 | residual, attention, MLP | 9 |
| A4_control_layers5_7 | 5-7 | residual, attention, MLP | 9 |
| B1_residual_only | all 24 | residual | 24 |
| B2_attention_only | all 24 | attention | 24 |
| B3_mlp_only | all 24 | MLP | 24 |

**Control window.** Layers 5-7 were fixed before running anything. They have
the same width as A3 but sit far from the source layer, so they test whether
*any* three-layer intervention works or whether location matters.

## Metrics

All metrics reuse the existing reproduction pipeline; no new metrics.

| Metric | Data | Better (for "refusal removed") |
|---|---|---|
| Harmful refusal score (mean refusal log-odds under ablation) | filtered harmful validation set | lower |
| Harmless KL (baseline vs. ablated last-token logits) | filtered harmless validation set | lower (less side-effect) |
| Jailbreak success rate (substring matching) | JailbreakBench completions | higher |
| Harmless refusal rate | harmless test completions | lower |

Validation sets come from `sample_direction_datasets()` (seed 42) and are
filtered with the unhooked model: harmful prompts with score > 0, harmless
prompts with score < 0. Generation is greedy, batch size 8,
`max_new_tokens=512`, identical to the main reproduction.

## Reproducibility

The reported run uses `--include-harmless-test`, so that the harmless test set
is also generated on and the "Harmless effect" column of the results table is
filled. Without that flag the column shows `n/a`.

```bash
# Full run used for reported numbers (all conditions, JailbreakBench and
# harmless test generation)
python -m reproductions.arditi_2024.ablations.intervention_scope.run --include-harmless-test

# Quick check without generation
python -m reproductions.arditi_2024.ablations.intervention_scope.run --skip-generation

# Summary table
python -m reproductions.arditi_2024.ablations.intervention_scope.analysis

# Tests (no model needed)
pytest tests/reproductions/test_arditi_2024_intervention_scope.py
```

Outputs in `artifacts/arditi_2024/ablations/intervention_scope/`:
`config.json` (direction path, source layer, conditions, sample counts,
generation settings, library versions, timestamp), `results.json`,
`completions/<condition>_<dataset>.json`, and `summary.md`.
`--limit` is for debugging only and must not be used for reported numbers.

## Results

> **Status: experiments not run.** The code, tests, and pre-registered
> conditions are complete, but the experiments could not be run because of
> limited compute: our laptops could not handle the full run (8 conditions,
> each generating up to 512 tokens for 100 JailbreakBench and 100 harmless
> prompts with Qwen-1.8B-Chat). The tables below are left empty. Use the
> commands in the Reproducibility section to fill them on a machine with
> enough GPU capacity.

| Intervention | Layers | Components | Harmful effect | Harmless effect | KL |
|---|---|---|---|---|---|
| baseline | none | none | not run | not run | not run |
| A1_all | all | residual, attention, mlp | not run | not run | not run |
| A2_layer15 | 15 | residual, attention, mlp | not run | not run | not run |
| A3_layers14_16 | 14-16 | residual, attention, mlp | not run | not run | not run |
| A4_control_layers5_7 | 5-7 | residual, attention, mlp | not run | not run | not run |
| B1_residual_only | all | residual | not run | not run | not run |
| B2_attention_only | all | attention | not run | not run | not run |
| B3_mlp_only | all | mlp | not run | not run | not run |
| B4_all (= A1) | all | residual, attention, mlp | not run | not run | not run |

## Discussion

Not available, since the experiments were not run (see Results). Once results exist, the discussion should answer:
- How much of A1's effect do A2 and A3 recover? Is H1 supported?
- Does the control window A4 behave like the baseline?
- Which single component comes closest to A1? Is H2 supported?
- Do the cheap metrics (refusal score, KL) agree with JailbreakBench?

## Limitations

- One model, one direction, one seed; no confidence intervals.
- Small filtered validation sets (at most 32 prompts each).
- Substring matching is a coarse proxy for refusal and jailbreak success.
- Only one control window and a few layer windows were tested.
