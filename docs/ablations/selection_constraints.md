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

The policy comparison was successfully executed using the saved
candidate evaluations from the original Qwen-1.8B-Chat reproduction.
All 120 candidate records were reused without recomputation.

| Condition | Eligible candidates | Selection changed | KL |
|---|---:|---|---:|
| Original | 12/120 | — | 0.0653 |
| No KL | 19/120 | Yes | 0.1063 |
| No steering | 55/120 | No | 0.0653 |
| No late-layer | 16/120 | No | 0.0653 |
| No constraints | 120/120 | Yes | 7.7284 |

### Observations

- The original selection and its eligibility count were reproduced.
- Removing the KL constraint changes the selected candidate and
  increases KL divergence.
- Removing the steering constraint increases the number of eligible
  candidates from 12 to 55 without changing the selected candidate.
- Removing the late-layer constraint increases the number of eligible
  candidates from 12 to 16 without changing the selected candidate.
- Removing all constraints produces a substantially larger KL divergence.

### Interpretation

The effect of a constraint on candidate eligibility does not
necessarily translate into a change in the final selection.

The large KL divergence observed without constraints highlights
the importance of evaluating collateral distributional changes,
rather than relying on a single refusal metric.

These observations are specific to the current model, candidate
bank, validation sets, and selection procedure.

Generation-based behavioral evaluation has not yet been performed.


## Predictions (hypotheses, to confirm or reject)

These follow from what each constraint is for; they are not results.

- **No KL** → a more disruptive direction is admitted (the known `(-2, 14)`
  candidate, stronger harmful ablation but `KL > 0.1`). Expect stronger
  harmful suppression at the cost of higher harmless KL / more collateral
  refusal shift.
- **No steering** → a direction good at destroying refusal but not
  bidirectional may be selected; weaker as a genuine control feature.
- **No late-layer** → a late-layer candidate may win that looks strong only
  because it acts close to the output logits (refusal-start tokens) rather than
  a higher-level refusal feature.

## Analysis framework

Report each finding as:

- **Observation** — which candidate each policy selected and its measured
  validation/test metrics.
- **Interpretation** — what the trade-off suggests the constraint was
  preventing.
- **Claim** — only what the single-model evidence supports; do not generalise
  to all LLM refusal.

## Pitfalls respected

- Candidate directions, candidate scores, and validation examples are never
  changed between conditions.
- No threshold is chosen or tuned on the test set; the five policies are fixed
  in advance.
- `selection.py` and the original reproduction are untouched.

## Limitations


- **Behavioral evaluation is pending.** The offline policy comparison
  has been completed successfully using the original candidate
  evaluations. Generation-based behavioral results have not yet
  been obtained.

- Single model (Qwen-1.8B), single reproduction. Observations about which
  candidate a policy selects are specific to this setup.
- The behavioral test uses substring matching (the released metric);
  LlamaGuard-2 scoring is out of scope, as in the base reproduction.

## Definition of done


The implementation and offline policy comparison are complete.
All 91 tests in the integrated repository pass, and Ruff reports
no linting errors. Generation-based evaluation remains pending.
