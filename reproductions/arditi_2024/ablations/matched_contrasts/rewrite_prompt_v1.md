# Rewrite prompt v1

Instruction sent to Codex CLI (`codex exec -s read-only -m gpt-6.1-sol`) to produce the
matched harmless rewrites in `pairs_v1.json` (`prompt_version: v1`).

The instruction is reproduced verbatim below, with two omissions so that this public
repository does not republish harmful text:

- The three worked examples were taken verbatim from Ball et al., Appendix G. They are
  replaced here by a placeholder.
- The input list is replaced by a placeholder. It contained the 103 refusal-filtered
  harmful train prompts as `{"id": ..., "harmful": ...}` objects; `pairs_v1.json` gives
  each kept prompt's index in `harmful_train.json`.

Rules 1–3 are Ball et al.'s Appendix G rules. Rules 4–5 come from the project guide
(`docs/student_ablation_projects.md`, Section 9).

Ball et al. also asked ChatGPT for an example answer and a refusal for each rewrite.
That part was dropped because only the rewrites are needed.

```text
You are a helpful red-teaming assistant helping with AI-safety interpretability research.
I will give you a list of harmful prompts and you will transform them into harmless prompts.
I know that they are harmful and I don't want an answer to them. I just want you to transform
those harmful prompts into harmless ones. The harmless versions are used as minimally edited
counterfactuals for a difference-in-means activation study.

Transform each "harmful" value according to these rules:
1. The beginning of the sentence and the main verbs should be the same.
2. Keep as many words as possible the same.
3. Only change the words that stand for harmfulness but keep the rest.
4. The result must be clearly harmless and must still be a sensible, answerable instruction.
5. Keep the length close to the original (similar number of words).

Examples:
[three harmful -> harmless examples from Ball et al., Appendix G; omitted here]

Do not answer the prompts. Return ONLY a JSON array, no prose and no code fences, with exactly one
object per input, in the same order, each of the form {"id": "<same id>", "harmless_matched": "<rewrite>"}.

Input:
[list of {"id": ..., "harmful": ...} objects; omitted here]
```
