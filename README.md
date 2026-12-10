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

## Attribution

Prompts, signal generation, and strict quote rule are adapted from:
- Anthropic PBC, `multi-agent-political-economy` (Apache License 2.0)
- Free Systems, `swarm-cascades` commit `60f6287` (Apache License 2.0)
