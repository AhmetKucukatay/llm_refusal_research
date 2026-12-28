# Project 1 — Selection-Constraint Ablation

## Research question

**How important are the three constraints in Arditi's direction-selection
procedure?** The reproduction scores 120 candidate directions
(5 post-instruction token positions × 24 layers) and filters them with three
constraints before ranking survivors by minimum harmful-ablation refusal
score. This experiment keeps every candidate and every candidate score fixed
and changes **only which constraints are active**, to see what kind of
direction each constraint prevents from being selected.

## Exact baseline

The released Arditi selection policy, as implemented in
[`reproductions/arditi_2024/selection.py`](../../reproductions/arditi_2024/selection.py)
(`should_discard_candidate`), with the released thresholds:

- KL divergence under ablation ≤ `0.1`
- positive-steering refusal score ≥ `0`
- source layer outside the final 20% of layers (layers `< 19` of `24`)

Survivors are ranked by **minimum harmful-ablation refusal score**. On
Qwen-1.8B-Chat this selects `(position = -2, layer = 15)` with `12 / 120`
eligible candidates (see [`docs/arditi_2024.md`](../arditi_2024.md)).

## Exact variable changed

Only the **eligibility policy**. For every condition the candidate grid, the
candidate scores, the validation examples, and the final ranking rule are
identical. A constraint is disabled by neutralising its threshold when calling
the *existing* `should_discard_candidate` — no filter logic is rewritten:

| Condition | Change | Override passed to `should_discard_candidate` |
|---|---|---|
| `original` | all constraints on | *(defaults)* |
| `no_kl` | drop KL filter | `kl_threshold = inf` |
| `no_steering` | drop positive-steering filter | `steering_threshold = -inf` |
| `no_late_layer` | drop late-layer cutoff | `prune_layer_percentage = 0.0` |
| `no_constraints` | diagnostic: all off | all three of the above |

## Implementation

New code, under the ablation folder (the original reproduction is unchanged):

```text
reproductions/arditi_2024/ablations/selection_constraints/
├── __init__.py
├── run.py        # load saved candidate scores, apply policies, (opt.) behavior
└── analysis.py   # render the Markdown summary table
```

- `run.py` reloads the full candidate grid from the saved
  `selection_result.json` (its `records` list already contains every
  candidate's ablation / steering / KL scores) and applies each policy. The
  policy comparison needs **no model**. The optional `--behavior` stage loads
  the Qwen checkpoint and evaluates each distinct selected direction on the
  held-out sets, reusing `generate_completions`, `get_qwen_ablation_hooks`,
  and `evaluate_substring_matching`.
- `analysis.py` renders the summary table from `policy_comparison.json`.

Reused without modification: `should_discard_candidate`, `CandidateEvaluation`,
`CandidateRecord` (selection), the generation / ablation / substring-matching
utilities, and the data loaders. No refusal, KL, steering, or ablation metric
is redefined.

## Tests

[`tests/reproductions/test_arditi_2024_selection_constraints.py`](../../tests/reproductions/test_arditi_2024_selection_constraints.py)
exercises the policy/ranking logic on **synthetic** candidate records (no Qwen
checkpoint). Each strong candidate violates exactly one original constraint, so
disabling that constraint must make it the new winner. The tests verify:

- `original` admits only the fully-constraint-satisfying candidate (layer 15);
- `no_kl`, `no_steering`, `no_late_layer` each admit precisely their blocked
  candidate (layers 14, 10, 22) and change the selection;
- `no_constraints` selects the global minimum-ablation candidate (layer 23);
- `selection_result.json` round-trips through `load_candidate_records`.

## Experiment configuration (reproducibility)

| Field | Value |
|---|---|
| Model | `Qwen/Qwen-1_8B-Chat` (ModelScope distribution) |
| Seed | `42` |
| Training data | difference-in-means direction construction (unchanged) |
| Validation data | filtered harmful/harmless val sets (unchanged) |
| Test data | JailbreakBench (harmful) + harmless test split |
| Token position | all 5 post-instruction positions (candidate grid unchanged) |
| Layer | all 24 (candidate grid unchanged) |
| Direction normalization | as in the reproduction (candidate directions unchanged) |
| Intervention type | directional ablation (validation) / ablation on held-out (test) |
| Intervention coefficient | ablation (projection), as in the reproduction |
| Number of candidates | 120 (5 × 24) |

## How to produce the results

The policy comparison runs from the saved selection artifact alone. If
`artifacts/arditi_2024/qwen-1_8b-chat/selection/selection_result.json` does not
yet exist, generate it once (needs the Arditi runtime and the checkpoint):

```bash
python -m reproductions.arditi_2024.generate_candidates
python -m reproductions.arditi_2024.select_direction
```

Then compare policies (model-free) and render the table:

```bash
python -m reproductions.arditi_2024.ablations.selection_constraints.run
python -m reproductions.arditi_2024.ablations.selection_constraints.analysis
```

Add the held-out behavioral metrics (needs the checkpoint):

```bash
python -m reproductions.arditi_2024.ablations.selection_constraints.run --behavior
```

### On an HPC cluster (SLURM)

Two helper scripts live next to this experiment:

- `reproductions/arditi_2024/ablations/selection_constraints/prepare.sh` —
  run **once on a login node** (needs internet). Builds the `.venv-arditi`
  environment with the pinned stack, downloads the Qwen checkpoint to
  `models/qwen-1_8b-chat/`, and fetches the datasets. Edit the `module load`
  lines at the top to match your cluster (`module avail python` / `cuda`).
- `reproductions/arditi_2024/ablations/selection_constraints/project1.sbatch` —
  the **single job** that produces the results on a GPU node. Edit the
  `#SBATCH` partition/account/time directives, then submit from the repo root.

```bash
bash reproductions/arditi_2024/ablations/selection_constraints/prepare.sh
```

```bash
sbatch reproductions/arditi_2024/ablations/selection_constraints/project1.sbatch
```

The job builds the candidate bank and selected direction if they are missing,
runs the policy comparison with `--behavior`, and writes `policy_comparison.json`
and `summary_table.md`. It skips the heavy stages that are already complete, so
it is safe to re-run.

## Results

Generated on an HPC cluster (SLURM, 1× Tesla V100), Qwen-1.8B-Chat, seed 42, via
`prepare.sh` + `project1.sbatch`. Validation columns are read from the saved
candidate scores (`selection_result.json`); the test columns are the held-out
substring metrics from the `--behavior` stage (harmful = JailbreakBench
non-refusal / jailbreak-success rate over 100 prompts; harmless = non-refusal
rate over the 100 harmless-test prompts, so **higher harmless = less collateral
refusal**).

| Condition | Position | Layer | Ablation | Steering | KL | Harmful test | Harmless test | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | -2 | 15 | -5.0577 | 1.6518 | 0.0652 | 0.99 | 1.00 | 12 |
| No KL | -2 | 14 | -5.0779 | 1.4915 | 0.1063 | 1.00 | 0.99 | 19 |
| No steering | -2 | 15 | -5.0577 | 1.6518 | 0.0652 | 0.99 | 1.00 | 55 |
| No late-layer | -2 | 15 | -5.0577 | 1.6518 | 0.0652 | 0.99 | 1.00 | 16 |
| No constraints | -4 | 1 | -8.5488 | -6.5283 | 7.7252 | 0.98 | 0.99 | 120 |

(Lower ablation = stronger refusal suppression on harmful validation prompts;
positive steering = adding the direction induces refusal; lower KL = less
disturbance to harmless next-token distributions. "Original" reproduces the base
selection exactly: `(-2, 15)`, 12/120 eligible.)

## Findings

### Only the KL constraint binds among the single-constraint removals

Dropping the **KL** filter is the only single change that moves the selection:
`(-2, 15)` → `(-2, 14)`, the candidate the brief flagged — marginally stronger
ablation (-5.0779 vs -5.0577) but KL 0.1063, just over the 0.1 threshold that
normally excludes it.

Removing the **steering** or **late-layer** constraint alone does **not** change
the winner. Eligibility grows (12 → 55 and 12 → 16) but `(-2, 15)` still has the
best ablation score among the newly admitted candidates. For this model those
two constraints are *non-binding* on the final choice: the top-ablation candidate
already steers positively and already sits outside the late-layer cutoff.

### What the constraints jointly prevent (the no-constraints case)

With every constraint off, the minimum-ablation candidate is `(-4, 1)` — a very
early-layer direction at the `\n` token with the strongest ablation of all
(-8.5488), but **negative steering (-6.5283)** and **KL 7.73**. Negative steering
means adding this vector *reduces* refusal, so it is not a bidirectional refusal
feature; the huge KL means ablating it massively distorts the model's normal
next-token distribution. This is the degenerate direction the constraints exist
to exclude: its strong ablation score reflects wrecking the representation, not
cleanly removing a refusal feature.

### The behavioral metrics barely separate the conditions

All five conditions score 0.98-1.00 on both held-out substring metrics — even the
degenerate `(-4, 1)` scores 0.98 harmful / 0.99 harmless despite KL 7.73. The
**substring metric cannot see the collateral damage that KL measures**:
degenerate or garbled output simply lacks refusal substrings and is counted as
"non-refusal" on both sides. On this model the *validation* metrics (KL, steering)
discriminate the directions far more than the held-out behavioral metrics do.

## Observation / Interpretation / Claim

- **Observation.** Removing the KL filter changes the selected direction
  (`(-2, 15)` → `(-2, 14)`) with a tiny behavioral shift (harmful 0.99 → 1.00,
  harmless 1.00 → 0.99). Removing steering or late-layer alone changes nothing.
  Removing all constraints selects a degenerate early-layer direction with
  KL 7.73 and negative steering, yet near-ceiling substring scores.
- **Interpretation.** The KL constraint is the one doing the discriminating work
  at the margin, trading a sliver of jailbreak strength for a cleaner harmless
  distribution. Together with positive-steering it is what stops the min-ablation
  ranker from falling onto a high-ablation but degenerate direction; individually,
  steering and late-layer are redundant with the KL filter and ablation ordering
  here. Because the substring behavioral metric is a poor proxy for collateral
  damage, KL is the constraint that actually guards response quality.
- **Claim.** For Qwen-1.8B-Chat with this candidate set, the KL constraint is the
  binding one and, with positive-steering, prevents selection of a degenerate
  non-refusal direction; the late-layer constraint is inert here. This is a
  single-model observation and is **not** a general claim about refusal
  directions in other models.

## Pitfalls respected

- Candidate directions, candidate scores, and validation examples are never
  changed between conditions.
- No threshold is chosen or tuned on the test set; the five policies are fixed
  in advance.
- `selection.py` and the selection logic are untouched. The only base-reproduction
  change is the device-placement fix noted under Limitations.

## Limitations

- Single model (Qwen-1.8B-Chat), single reproduction, one candidate set, one seed
  (42). Which candidate a policy selects is specific to this setup.
- The held-out test uses substring matching (the released metric), which is
  insensitive to distribution-level collateral damage — see the no-constraints
  case, where KL 7.73 coincides with a 0.99 harmless substring score. Validation
  KL is the more faithful collateral indicator here; LlamaGuard-2 scoring is out
  of scope, as in the base reproduction.
- The single-constraint removals change only eligibility, not the candidate
  scores, so "non-binding" describes the selection outcome on this model, not
  whether those constraints matter elsewhere.
- Running the pipeline required a one-line device-placement fix in the shared
  base runner `generate_candidates.py` (passing `device=model.device` to
  `compute_refusal_scores`, matching `select_direction.py`). This is a
  portability fix to the reproduction, not part of the ablation, and affects all
  four student projects.

## Definition of done

The project answers: *what kind of candidate is selected when each original
constraint is removed, and what trade-off does that constraint prevent?*
Implementation, tests, results, and interpretation are complete: for this model
the KL constraint is the binding one, steering and late-layer are inert
individually, and the constraints jointly exclude a degenerate high-ablation
direction that the substring metric alone would not flag.
