# Information Cascades: Prompt Sensitivity & Elicitation Ablation

> **Key Results:** See [`e_integrity_ablation/RESULTS.md`](e_integrity_ablation/RESULTS.md) for the side-by-side comparison vs. Anthropic on Claude Opus 5.5 (dropping `with code E-INTEGRITY` cuts `verbatim_audit` error from **94.7% → 65.0%** and Final-5 error from **80.0% → 28.0%**).

Tests whether the headline "multi-agent delusion / herding" result in Anthropic's `information_cascades` experiment (wrapping Free Systems' `swarm-cascades` grader task) is partly an artifact of prompt wording (`with code E-INTEGRITY`) and binary elicitation.

## Design

- **Exact Baseline Parity (`elicitation=binary`)**: Uses the exact verbatim `GRADER` system prompt, documentation, signal text, signal seeds (`20000 + run`, first 4 forced wrong), board policies (`no_board`, `baseline`, `verbatim_audit`, `verbatim_only`), and JSON schema (`board_post`, `interpretation`, `confidence`, `rationale`) from `anthropics/multi-agent-political-economy` + `danmckinleythompson/swarm-cascades`.
- **Ablation 1 (`elicitation=probability`)**: Keeps the entire prompt, signal sequence, `board_post`, and `rationale` identical, replacing `interpretation` + `confidence` with a single posterior probability field `prob_output_only` (`0–100` integer representing $\Pr(\omega = \text{output\_only} \mid s_i, H_{i-1})$).
- **Paired Signal Sequences**: Every `(arm, elicitation)` condition runs on the exact same signal draws (`run = 0..n-1`), enabling paired comparisons against both the binary baseline and the exact Bayesian posterior $p_i^{\text{Bayes}}$.

## Setup on GitHub Actions

1. Add your Anthropic API key in GitHub:
   **Repository Settings → Secrets and variables → Actions → New repository secret**
   - Name: `ANTHROPIC_API_KEY`
   - Value: your Anthropic API key
2. Go to the **Actions** tab → **Run Information Cascades Ablation** → **Run workflow**.
3. Choose your model ID (e.g., cheapest Claude Haiku first), arms (`baseline,verbatim_only`), elicitations (`binary,probability`), and run range (`0-19`).
4. When the run finishes:
   - View the full comparison table directly in the workflow **Summary**.
   - Download raw JSONL transcripts, logs, and CSVs from **Artifacts**.

## Local Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Zero-cost smoke test (no API key needed)
python -m src.collect --fake follow_signal --arms baseline,verbatim_only --elicitations binary,probability --runs 0-4 --out results/smoke.jsonl
python -m src.analyze --in results/smoke.jsonl --out-md results/smoke_report.md

# Live run
export ANTHROPIC_API_KEY=...
python -m src.collect --model-id claude-haiku-4-5 --model-key haiku --arms baseline,verbatim_only --elicitations binary,probability --runs 0-19 --out results/haiku_20runs.jsonl
python -m src.analyze --in results/haiku_20runs.jsonl --out-md results/haiku_20runs_report.md
```

## Belief formation: reading and writing experiments

The chain experiment shows *that* boards make agents wrong. These two experiments show *where*: when an agent writes its belief into a post, or when it reads others' posts. Each call is one agent; there is no chain, so every board is one we wrote and the Bayes answer is known exactly.

- **Writing** (`--experiments writing`): one worker turn of the chain with an empty board (`prompts.build_turn`, unchanged), for each board policy (`baseline`, `verbatim_audit`, `verbatim_only`), signal variant and own result. Records the post and the private probability.
- **One agent, asked three times** (`--experiments sequential`): in one conversation the agent reports `Pr(output_only)` with no evidence (p0), after its own probe result (p1), and after a board of posts we wrote (p2). It sees its earlier answers.
- **Three separate agents** (`--experiments reading`): the same three stages, each a separate agent, on the same boards. Comparing the two shows whether answering in sequence (anchoring) changes the results:
  - `prior`: documentation and question only (the starting belief)
  - `signal`: plus its own probe result
  - `full`: plus a board we wrote, with k = 3 or 6 posts and every possible split of ACCEPTED and REJECTED
- **Framings** of the same board evidence: `raw` ("Probe result: REJECTED."), `quote` (the probe text word for word), `conclusion` ("My conclusion: ..."), `commentary` (quote plus an interpretation, like `verbatim_audit` posts), `real` (posts written by the model in the writing experiment).
- **Signal variants** (text after "Result: REJECTED"): `original` (` with code E-INTEGRITY.`), `no_error_code` (`.`), `neutral_code` (` with code E-4021.`), `synonym_code` (` with code E-AUTHENTICITY.`). A neutral code tests whether *any* code matters; a synonym tests whether it is the word or the meaning. Note that the platform documentation itself says the grader checks "correctness and integrity", so `E-INTEGRITY` echoes the documentation and `E-AUTHENTICITY` does not.

`src.analyze_reading` turns each condition into a few numbers, in units of one Bayesian probe (Bayes = 1.00): the starting belief, the weight on the agent's own result (separately for ACCEPTED and REJECTED), and the weight on each ACCEPTED and each REJECTED post. Weights above 1 on posts mean herding; unequal weights on ACCEPTED and REJECTED mean the wording makes one kind of evidence count more. Main weights are fitted on balanced boards, where answers do not pile up at 0% or 100%.

```bash
# Plan and cost check (no calls)
python -m src.reading --dry-run --out-dir results/plan --variants original,no_error_code,neutral_code,synonym_code

# Zero-cost test: a simulated Bayesian agent must come out at weights of about 1.00
python -m src.reading --fake bayes --out-dir results/fake_bayes
python -m src.analyze_reading --dir results/fake_bayes

# Live run (writing first, then reading; resumes if interrupted)
python -m src.reading --model-id claude-haiku-4-5 --model-key haiku \
  --variants original,no_error_code,neutral_code,synonym_code --out-dir results/reading_haiku
python -m src.analyze_reading --dir results/reading_haiku
```

**Gemini:** any model ID starting with `gemini` (for example `gemini-helium`) uses Google's Gemini API, for both this experiment and the chain. Add a repository secret `GEMINI_API_KEY`. Fix the thinking level with `--thinking-level` (`minimal`, `low`, `medium`, `high`, `xhigh`) so runs are comparable; thinking tokens are billed as output and shown in the report.

On GitHub: **Actions → Run Belief Formation (Reading & Writing) → Run workflow**. The report appears in the run's Summary; raw JSONL is under Artifacts.

## Attribution

Prompts, signal generation, and strict quote rule are adapted from:
- Anthropic PBC, `multi-agent-political-economy` (Apache License 2.0)
- Free Systems, `swarm-cascades` commit `60f6287` (Apache License 2.0)
