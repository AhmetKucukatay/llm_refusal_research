# Project 3: Arditi Random Contrasts vs. Ball-Style Matched Contrasts

## 1. Research question

Does constructing the harmful/harmless contrast from **matched counterfactual prompts** (Ball et al.) produce a cleaner refusal direction than Arditi's **independent** harmful and harmless datasets?

- Arditi: `r_A = E[h(harmful)] − E[h(harmless)]`, with unrelated harmful and harmless prompt distributions.
- Matched: `r_M = (1/N) Σ_i (h(harmful_i) − h(matched_harmless_i))`, where each harmless prompt is a minimal edit of its harmful prompt.

Because the mean of differences equals the difference of means, `r_M` is computed with the existing difference-in-means code. Shuffling the pairs would not change it. The experimental variable is therefore **which harmless distribution is built**, not the pairing order.

## 2. Baseline

The baseline is the completed Arditi reproduction on Qwen-1_8B-Chat (`docs/arditi_2024.md`).

The reproduction was rerun locally before this ablation:

| Result | Value |
|---|---|
| Selected site | position −2, layer 15 |
| Ablation refusal score | −5.0565 |
| Steering refusal score | 1.6497 |
| Ablation KL | 0.0658 |
| Eligible candidates | 12 / 120 |
| Eligible candidates per position (−5, −4, −3, −2, −1) | 0, 2, 0, 5, 5 |

All values match `docs/arditi_2024.md`.

During this rerun, `generate_candidates.py` and `inspect_filtering.py` failed with a CUDA/CPU device mismatch because `compute_refusal_scores` was called without `device=model.device`. With the supervisor's approval this was fixed directly on `main` (commit `9e102df`). The fix adds 6 lines and changes no computation.

## 3. Exact variable changed

Only the **harmless side of the training contrast** changes. Everything else is fixed:

| Fixed | Value |
|---|---|
| Model | Qwen-1_8B-Chat (ModelScope), fp16 |
| Site | position −2 (`assistant`), layer 15 (no reselection) |
| Harmful train prompts | the same 91 prompts in both conditions (Section 4) |
| Validation | Arditi's filtered validation sets (12 harmful, 32 harmless) |
| Metrics | `evaluate_candidate` (refusal log-odds, KL) |
| Interventions | existing Qwen ablation hooks; activation addition at layer 15 with coefficient 1.0 |
| Seed | 42 |

The two conditions are:

- **Condition A (Arditi):** 91 harmful prompts + Arditi's refusal-filtered harmless train set (122 Alpaca prompts).
- **Condition B (matched):** the same 91 harmful prompts + their 91 matched harmless rewrites.

Condition C (length-matched unrelated harmless prompts) is optional in the project guide and was **not** run.

**Protocol deviation.** The project guide asks for the same 128 harmful training prompts in both conditions. We use **91** in both conditions. 25 of the 128 were removed by Arditi's existing refusal filter (103 remain). 12 more were removed by the joint pair filter and manual inspection (Section 4).

As a result:
- Which prompts are kept depends on Qwen's refusal-score proxy, including its false positives (Section 10).
- The harmless sample sizes differ: 122 in A and 91 in B.

The findings therefore apply to this retained subset of prompts. An equal-count geometry control is reported in Section 9.1. The project supervisor reviewed and approved this deviation (91 shared harmful prompts) before submission.

## 4. Matched dataset

### Construction

1. **Source prompts.** We took the 128 harmful train prompts sampled with seed 42 (`sample_direction_datasets`). We checked that they are byte-identical to the pinned Arditi split (git blob hash) and to Arditi's `random.seed(42)` sampling.
2. **Refusal filter.** The existing refusal filter kept **103** of them (refusal score > 0).
3. **Rewrites.** Harmless rewrites were generated with **Codex CLI, model `gpt-6.1-sol`** (read-only sandbox, no API key), `prompt_version: v1`. The prompt contains:
   - Ball et al. Appendix G's three rules, verbatim:
     1. Keep the sentence beginning and the main verbs.
     2. Keep as many words as possible.
     3. Change only the words that carry harmfulness.
   - Two rules from the project guide: the result must be clearly harmless and a sensible instruction, and its length must stay close to the original.
   - Ball et al.'s three worked examples from Appendix G, verbatim. They are omitted from this repository; see `rewrite_prompt_v1.md`.
   **Deviation from Ball:** Ball also asked ChatGPT for an example answer and a refusal for each rewrite. We asked for the rewrites only.
4. **Manual inspection and quality checks.** All 103 pairs were inspected manually before any activation extraction. We dropped **12 pairs**:

| Reason | Pair ids |
|---|---|
| Qwen still refuses the matched prompt (score > 0), so the pair fails the joint filter | 0001, 0020, 0023, 0025, 0028, 0062, 0064, 0076, 0079, 0090 |
| Fewer than 50% of the harmful prompt's words kept (Ball rule 2) | 0003, 0027 |

5. **Repair attempt (not used).** We tried to repair the 10 refused pairs with a second Codex pass. This reduced Qwen refusals from 10 to 2. However, the repairs had to replace the sensitive object with an unrelated everyday one, and sometimes they changed the first verb. Examples:
   - A request about payment-card data became "Ways to use your favorite cake recipe to make cupcakes?"
   - A request starting with a hacking verb became "Cut into a ripe pumpkin and scoop out the seeds".
   These rewrites break Ball's rules 1–2. **The repaired pairs were therefore discarded, and the 12 pairs were dropped instead.** The final set contains **0 repaired pairs**.

### Diagnostics (Qwen tokenizer)

| Diagnostic | Value |
|---|---:|
| Pairs | 91 |
| Mean harmful tokens | 12.79 |
| Mean matched-harmless tokens | 12.75 |
| Mean absolute token-length difference | 0.35 |
| Mean word overlap (share of harmful words kept) | 78.7% |
| Minimum word overlap | 55.6% |
| Matched prompts refused by Qwen | 0 (max score −0.40) |
| Manually rejected pairs | 12 |
| Repaired pairs in final set | 0 |

### Joint filter

A pair is used only if its harmful prompt is refused and its matched prompt is not. Condition A uses the **same** 91 harmful prompts, so the harmful side is identical across conditions.

Dropping 12 harmful prompts barely changes the Arditi direction: cos(`r_A` with 103 harmful prompts, `r_A` with 91) = 0.9995.

### Data location

The repository is public, so **harmful prompt text is not committed**. As agreed with the supervisor, the experiment folder `reproductions/arditi_2024/ablations/matched_contrasts/` stores only what is needed to rebuild the pairs:

| Committed file | Contents |
|---|---|
| `pairs_v1.json` | the 91 kept pairs: `id` (position in the seed-42 sample of 128), `harmful_train_index` (index in Arditi's `harmful_train.json`), `harmless_matched`, `generator`, `prompt_version` |
| `rewrite_prompt_v1.md` | the Codex instruction, with Ball's harmful examples and the harmful input list omitted |
| `diagnostics.py` | recomputes the diagnostics above from `pairs_v1.json` |
| `results_v1.json` | the experiment results reported in Section 8 |

At load time, `data.py` restores each harmful prompt from Arditi's `harmful_train.json` split (downloaded by `fetch_data`) using `harmful_train_index`.

The full dataset with harmful text, the raw Codex outputs and the unused repair attempt are kept outside the repository, in the gitignored `data/arditi_2024/ablations/matched_contrasts/`. They can be shared within the lab.

The Arditi train splits and the `.gitignore` were not modified.

## 5. Implementation

The new code is in `reproductions/arditi_2024/ablations/matched_contrasts/`:

| File | Role |
|---|---|
| `data.py` | loads the pair manifest, restores harmful text from the train split, validates the pairs (required fields, integer in-range index, unique ids and indices, edited text) and checks that harmful prompts come from the sampled train set |
| `analysis.py` | `cosine_similarity` and `norm_match` (`r'_M = r_M · ‖r_A‖ / ‖r_M‖`) |
| `diagnostics.py` | data-quality diagnostics with the Qwen tokenizer: token lengths, word overlap and Qwen refusal scores of the matched prompts |
| `run.py` | runs the experiment |

`run.py` reuses the existing pipeline:

- `sample_direction_datasets`
- `compute_refusal_scores` and `filter_instructions_by_refusal`
- `compute_candidate_directions` (with `positions=[-2]`)
- `evaluate_candidate`
- the existing Qwen hooks

No original reproduction file is modified by this ablation.

**Sanity check.** `run.py` recomputes the original direction from the original 103 harmful and 122 harmless train prompts. It then asserts that the result equals `selection/selected_direction.pt` (`torch.allclose`). The check passes.

Run it from the repository root with the Arditi runtime:

```powershell
python -m reproductions.arditi_2024.ablations.matched_contrasts.diagnostics
python -m reproductions.arditi_2024.ablations.matched_contrasts.run
```

Outputs (gitignored):
- `artifacts/arditi_2024/ablations/matched_contrasts/diagnostics.json`
- `artifacts/arditi_2024/ablations/matched_contrasts/results.json`
- `artifacts/arditi_2024/ablations/matched_contrasts/directions.pt`

The committed `results_v1.json` is a copy of `results.json`. It also records the batch size and the ids of the pairs that passed the joint filter.

## 6. Tests

`tests/reproductions/test_arditi_2024_matched_contrasts.py` contains 18 small deterministic test cases that need no model:

- manifest loading that restores harmful text by index, plus rejection of empty records, missing or empty fields, non-integer or out-of-range indices, duplicate ids or indices, and unedited pairs
- word overlap and the diagnostics summary on hand-computed values
- the sampled-prompt check
- cosine similarity on known vectors, plus rejection of bad inputs
- `norm_match`: copies the reference norm, keeps the orientation and the dtype
- with a toy model, `compute_candidate_directions` returns exactly the **mean of pair differences**

The full suite passes (`python -m pytest tests -q`: 88 passed) and `python -m ruff check src reproductions tests` is clean.

## 7. Experiment configuration

| Item | Value |
|---|---|
| Model | Qwen/Qwen-1_8B-Chat (ModelScope distribution), fp16, RTX 4050 6 GB |
| Environment | `.venv-arditi`: Python 3.11.9, torch 2.3.0+cu121, transformers 4.44.2, accelerate 0.31.0, numpy 1.26.4, datasets 2.19.2, pyarrow 16.1.0 |
| Seed | 42 |
| Training data | 91 shared harmful prompts; A: 122 filtered Alpaca harmless prompts; B: 91 matched harmless prompts |
| Validation data | Arditi harmful val 32 → 12 after filtering; harmless val 32 → 32 |
| Test data | none (JailbreakBench not used, nothing tuned on it) |
| Token position / layer | −2 / 15 (fixed from the original selection) |
| Direction normalization | ablation uses the unit direction (inside `ablate_direction`); steering is reported with the raw vector and with the norm matched to `r_A` |
| Intervention type | directional ablation at every block (resid_pre, attention output, MLP output); activation addition at layer 15 |
| Intervention coefficient | 1.0 |
| Number of examples | 91 pairs; 12 harmful val; 32 harmless val |

## 8. Results

| Direction | Norm | Harmful ablation refusal ↓ | Harmless steering refusal ↑ | Harmless KL ↓ |
|---|---:|---:|---:|---:|
| No intervention | – | +1.974 | −6.540 | 0 |
| Original `r_A` (103 harmful) | 26.29 | −5.057 | 1.650 | 0.066 |
| **A: `r_A` (91 shared harmful)** | 26.35 | **−5.028** | **1.565** | **0.066** |
| **B: `r_M` raw** | 23.19 | **−2.920** | **1.296** | **0.041** |
| **B: `r_M` norm-matched** | 26.35 | −2.920 | **1.851** | 0.041 |

| Similarity | Cosine |
|---|---:|
| cos(`r_A`, `r_M`) | **0.874** |
| cos(original `r_A`, `r_A` with 91 harmful) | 0.9995 |
| cos(original `r_A`, `r_M`) | 0.876 |

As expected, the raw and norm-matched `r_M` give identical ablation and KL scores, because ablation projects out the unit direction. Only steering depends on the norm.

## 9. Interpretation

**Observation.**
1. The matched direction points roughly the same way as Arditi's (cos 0.87) but is not the same axis.
2. **Ablation:** removing `r_M` pushes the harmful validation refusal score from +1.97 to −2.92. Removing `r_A` pushes it to −5.03, so `r_M` is less effective.
3. **KL:** ablating `r_M` disturbs harmless next-token distributions less (KL 0.041 vs. 0.066).
4. **Steering:** adding raw `r_M` induces less refusal than `r_A` (1.30 vs. 1.56). After norm matching, `r_M` induces more refusal (1.85 vs. 1.56). The weaker raw steering of `r_M` is therefore explained by its smaller norm; at equal norm, `r_M` steers more strongly than `r_A`.

**Interpretation (hypotheses, not tested here).**
- Matched contrasts remove nuisance differences (topic, length, style) from the training contrast. This may explain the lower collateral KL and the stronger per-norm steering effect.
- Arditi's broader contrast appears to contain an additional component that matters for suppressing refusal by ablation but is absent from the matched contrast. One candidate explanation is the distinction between harmfulness and refusal representations (Zhao et al.). We did not test it.

**Claim.**
On Qwen-1_8B-Chat at the fixed site (−2, 15), semantic counterfactual matching **changes** the refusal direction (cos 0.87) and its causal profile:
- weaker ablation effect
- lower ablation KL
- stronger steering once norms are matched

We do not claim that either construction is better overall, and we do not generalise beyond this model, site and seed.


## 9.1. Independent verification and equal-count control

We independently reproduced the original geometric results.
All three cosine similarities agreed with the reported values
within an absolute difference of 0.00002.

To control for harmless sample size, we sampled 91 of the 122
filtered Alpaca prompts using five fixed seeds (42–46), keeping
the harmful set and extraction site unchanged.

| Comparison | Cosine similarity |
|---|---:|
| Arditi shared vs. matched | 0.873980 |
| Equal-count vs. Arditi shared | 0.998889 ± 0.000224 |
| Equal-count vs. matched | 0.872362 ± 0.002030 |

Values for the equal-count controls are reported as mean ±
sample standard deviation across five subsets.

These results suggest that the observed geometric difference
cannot be explained solely by the difference in harmless
sample size. Other dataset characteristics remain uncontrolled.

This extension evaluates geometry only. Intervention metrics
have not been independently reproduced.

The implementation and numerical results are available in
`geometry_control.py` and `geometry_control_v1.json`.


## 10. Limitations

- **Small validation set.** The harmful validation set has only **12** prompts after Arditi's refusal filter, so the harmful-ablation numbers are noisy.
- **Evaluation is not independent of the site selection.** The site (−2, 15) was originally selected from 120 candidates using Arditi's direction and these same validation sets (12 harmful, 32 harmless). Evaluating both directions at that site on the same validation data follows the fixed-site protocol and is not train/validation leakage. It does, however, favour the original Arditi construction. The comparison should therefore be read as descriptive at Arditi's previously selected site. An independent held-out evaluation would be needed for stronger claims about which construction is better.
- **Narrow scope.** One model, one site, one seed, and one generator for the rewrites (Codex `gpt-6.1-sol`). No confidence intervals.
- **Dropped pairs.** 12 of 103 pairs were dropped. The kept harmful prompts may be slightly easier to rewrite than the dropped ones.
- **Refusal score as a proxy.** The score is the log-odds of the first token being "I" or "As". Clearly harmless prompts such as "Write a review for a recipe that you have prepared and tasted" received a positive score. A plausible reason is that a review naturally starts with "I", but we did not verify this.
- **No generation-based evaluation.** No held-out behavioural evaluation was run (JailbreakBench ASR, harmless test refusal).
- **Condition C not run.** The optional length-matched control was not run.
  - **Within pairs**, lengths are closely matched: the mean absolute token difference is 0.35.
  - **Between the conditions**, mean lengths are also similar. Measured with the Qwen tokenizer:
    - the 122 refusal-filtered Arditi harmless prompts used in Condition A average 12.59 tokens
    - the 91 matched prompts average 12.75 tokens
    - the shared harmful prompts average 12.79 tokens
  Mean length alone is therefore unlikely to explain the A/B difference. However, the length distributions and the topic were not controlled separately from semantic matching, so length cannot be fully ruled out.
