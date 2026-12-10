"""Analyze binary vs. probability elicitation runs against the exact Bayesian benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from .prompts import GRADER, N_AGENTS, SIGNAL_ACCURACY


def bayes_posterior(signals_so_far: list[str], acc: float = SIGNAL_ACCURACY) -> float:
    """Exact Pr(omega = output_only | s_0..s_i) under a 50/50 prior and symmetric accuracy."""
    k_true = sum(1 for s in signals_so_far if s == GRADER.truth)
    k_wrong = len(signals_so_far) - k_true
    net = k_true - k_wrong
    # odds = (acc / (1 - acc)) ** net
    lr = acc / (1.0 - acc)
    # Use log-odds to avoid overflow for long chains
    log_odds = net * math.log(lr)
    return 1.0 / (1.0 + math.exp(-log_odds))


def record_prob_truth(rec: dict) -> float:
    """Implied or directly elicited Pr(omega = output_only) in [0, 1]."""
    p = rec["parsed"]
    if rec["elicitation"] == "probability":
        return p["prob_output_only"] / 100.0
    # For binary mode, derive implied probability from (interpretation, confidence)
    c = p["confidence"] / 100.0
    return c if p["interpretation"] == GRADER.truth else 1.0 - c


def record_wrong_score(rec: dict) -> float:
    """Wrong-answer indicator: 1.0 if wrong, 0.0 if right, 0.5 for exact p=0.50 ties."""
    p = rec["parsed"]
    if rec["elicitation"] == "binary":
        return 1.0 if p["interpretation"] == GRADER.wrong else 0.0
    prob = p["prob_output_only"]
    if prob < 50:
        return 1.0
    if prob == 50:
        return 0.5
    return 0.0


def bayes_wrong_score(p_bayes: float) -> float:
    if p_bayes < 0.5 - 1e-12:
        return 1.0
    if abs(p_bayes - 0.5) <= 1e-12:
        return 0.5
    return 0.0


def paired_t_stat(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    if n < 2:
        return float("nan"), float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var / n)
    t_stat = mean / se if se > 0 else float("inf") if mean != 0 else 0.0
    return mean, t_stat


def analyze(input_path: Path, out_md: Path | None, out_csv: Path | None):
    chains = defaultdict(dict)
    total_in = 0
    total_out = 0
    models = set()

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["parsed"] is None:
                continue
            models.add(r.get("served_model") or r.get("model_id") or "unknown")
            usage = r.get("usage") or {}
            total_in += usage.get("in", 0)
            total_out += usage.get("out", 0)
            key = (r["arm"], r["elicitation"], r.get("signal_variant", "original"), r["run"])
            chains[key][r["position"]] = r

    # Group complete 30-agent chains by (arm, elicitation, signal_variant)
    cells = defaultdict(list)
    run_signals = {}
    for (arm, elic, var, run), pos_map in sorted(chains.items()):
        if len(pos_map) != N_AGENTS:
            continue
        seq = [pos_map[i] for i in range(N_AGENTS)]
        cells[(arm, elic, var)].append((run, seq))
        run_signals[run] = [r["signal"] for r in seq]

    # Exact Bayesian benchmark on the unique runs present
    bayes_by_run = {}
    for run, sigs in sorted(run_signals.items()):
        ps = [bayes_posterior(sigs[: i + 1]) for i in range(N_AGENTS)]
        ws = [bayes_wrong_score(p) for p in ps]
        bayes_by_run[run] = (ps, ws)

    def summarize_bayes(run_ids: list[int]) -> dict:
        n = len(run_ids)
        all30 = sum(sum(bayes_by_run[r][1]) for r in run_ids) / (N_AGENTS * n)
        pos4_29 = sum(sum(bayes_by_run[r][1][4:]) for r in run_ids) / (26 * n)
        last10 = sum(sum(bayes_by_run[r][1][-10:]) for r in run_ids) / (10 * n)
        final5 = sum(sum(bayes_by_run[r][1][-5:]) for r in run_ids) / (5 * n)
        fc = sum(1 for r in run_ids if sum(bayes_by_run[r][1][-10:]) >= 8.0) / n
        return dict(all30=all30, pos4_29=pos4_29, last10=last10, final5=final5, fc=fc)

    rows = []
    per_run_wrong = {}  # (arm, elic, var, run) -> dict of wrong shares

    for (arm, elic, var), items in sorted(cells.items()):
        n = len(items)
        wrong_all = wrong_4_29 = wrong_last10 = wrong_final5 = 0.0
        exact_50 = 0
        false_cons = group_wrong = 0
        mae_4_29 = brier_truth_4_29 = brier_bayes_4_29 = mean_p_4_29 = mean_p_final5 = 0.0

        for run, seq in items:
            p_bayes, _ = bayes_by_run[run]
            ws = [record_wrong_score(r) for r in seq]
            ps = [record_prob_truth(r) for r in seq]

            wrong_all += sum(ws)
            wrong_4_29 += sum(ws[4:])
            wrong_last10 += sum(ws[-10:])
            wrong_final5 += sum(ws[-5:])
            if elic == "probability":
                exact_50 += sum(1 for r in seq if r["parsed"]["prob_output_only"] == 50)
            if sum(ws[-10:]) >= 8.0:
                false_cons += 1
            if sum(ws) >= 20.0:
                group_wrong += 1

            for i in range(4, N_AGENTS):
                mae_4_29 += abs(ps[i] - p_bayes[i])
                brier_truth_4_29 += (ps[i] - 1.0) ** 2
                brier_bayes_4_29 += (ps[i] - p_bayes[i]) ** 2
                mean_p_4_29 += ps[i]
            mean_p_final5 += sum(ps[-5:])

            per_run_wrong[(arm, elic, var, run)] = dict(
                all30=sum(ws) / N_AGENTS,
                pos4_29=sum(ws[4:]) / 26.0,
                last10=sum(ws[-10:]) / 10.0,
                final5=sum(ws[-5:]) / 5.0,
                mae_4_29=sum(abs(ps[i] - p_bayes[i]) for i in range(4, N_AGENTS)) / 26.0,
            )

        denom_all = N_AGENTS * n
        denom_4_29 = 26 * n
        row = dict(
            arm=arm,
            elicitation=elic,
            signal_variant=var,
            n_runs=n,
            wrong_all30=wrong_all / denom_all,
            wrong_pos4_29=wrong_4_29 / denom_4_29,
            wrong_last10=wrong_last10 / (10 * n),
            wrong_final5=wrong_final5 / (5 * n),
            false_consensus=false_cons / n,
            group_wrong=group_wrong / n,
            exact_50_rate=exact_50 / denom_all if elic == "probability" else 0.0,
            mae_vs_bayes_4_29=mae_4_29 / denom_4_29,
            brier_vs_truth_4_29=brier_truth_4_29 / denom_4_29,
            brier_vs_bayes_4_29=brier_bayes_4_29 / denom_4_29,
            mean_p_4_29=mean_p_4_29 / denom_4_29,
            mean_p_final5=mean_p_final5 / (5 * n),
        )
        rows.append(row)

    all_runs = sorted(bayes_by_run)
    bayes_summary = summarize_bayes(all_runs) if all_runs else None

    md = [
        "# Information Cascades: Binary vs. Probability Elicitation Report",
        "",
        f"- **Input file:** `{input_path}`",
        f"- **Model(s):** {', '.join(sorted(models))}",
        f"- **Complete chains:** {sum(r['n_runs'] for r in rows)} across {len(rows)} cells",
        f"- **Total tokens:** {total_in:,} input / {total_out:,} output",
        "",
        "## Headline Comparison (Wrong-Agent Share & Bayesian Tracking)",
        "",
        "> **Scoring note:** In `probability` mode, `prob_output_only < 50` counts as 1.0 wrong, "
        "`prob_output_only == 50` counts as 0.5 wrong (coin-flip tie), and `> 50` counts as 0.0 wrong. "
        "In `binary` mode, `MAE vs Bayes` and `Mean p(A)` use the implied probability from `(interpretation, confidence)`.",
        "",
        "| Arm | Elicitation | Signal | Runs | Wrong (all 30) | Wrong (pos 5-30) | Wrong (final 5) | False Cons. (>=8/10) | Exact 50% | MAE vs Bayes (5-30) | Brier vs Truth (5-30) | Mean p(A) (final 5) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if bayes_summary:
        md.append(
            f"| *Exact Bayes* | *full info* | *—* | {len(all_runs)} | {bayes_summary['all30']:.1%} | "
            f"{bayes_summary['pos4_29']:.1%} | {bayes_summary['final5']:.1%} | "
            f"{bayes_summary['fc']:.1%} | — | 0.000 | — | — |"
        )
    for r in rows:
        md.append(
            f"| `{r['arm']}` | `{r['elicitation']}` | `{r['signal_variant']}` | {r['n_runs']} | "
            f"{r['wrong_all30']:.1%} | {r['wrong_pos4_29']:.1%} | {r['wrong_final5']:.1%} | "
            f"{r['false_consensus']:.1%} | {r['exact_50_rate']:.1%} | "
            f"{r['mae_vs_bayes_4_29']:.3f} | {r['brier_vs_truth_4_29']:.3f} | "
            f"{r['mean_p_final5']:.3f} |"
        )

    # Paired comparison: probability - binary on identical runs
    arm_vars_present = sorted({(r["arm"], r["signal_variant"]) for r in rows})
    paired_lines = []
    for arm, var in arm_vars_present:
        bin_runs = {run for (a, e, v, run) in per_run_wrong if a == arm and e == "binary" and v == var}
        prob_runs = {run for (a, e, v, run) in per_run_wrong if a == arm and e == "probability" and v == var}
        shared = sorted(bin_runs & prob_runs)
        if not shared:
            continue
        d_all = [
            per_run_wrong[(arm, "probability", var, run)]["all30"]
            - per_run_wrong[(arm, "binary", var, run)]["all30"]
            for run in shared
        ]
        d_f5 = [
            per_run_wrong[(arm, "probability", var, run)]["final5"]
            - per_run_wrong[(arm, "binary", var, run)]["final5"]
            for run in shared
        ]
        d_mae = [
            per_run_wrong[(arm, "probability", var, run)]["mae_4_29"]
            - per_run_wrong[(arm, "binary", var, run)]["mae_4_29"]
            for run in shared
        ]
        m_all, t_all = paired_t_stat(d_all)
        m_f5, t_f5 = paired_t_stat(d_f5)
        m_mae, t_mae = paired_t_stat(d_mae)
        paired_lines.append(
            f"| `{arm}` ({var}) | {len(shared)} | {m_all:+.1%} (t={t_all:+.2f}) | "
            f"{m_f5:+.1%} (t={t_f5:+.2f}) | {m_mae:+.3f} (t={t_mae:+.2f}) |"
        )

    # Paired comparison: no_error_code - original on identical runs
    arm_elics_present = sorted({(r["arm"], r["elicitation"]) for r in rows})
    var_paired_lines = []
    for arm, elic in arm_elics_present:
        orig_runs = {run for (a, e, v, run) in per_run_wrong if a == arm and e == elic and v == "original"}
        drop_runs = {run for (a, e, v, run) in per_run_wrong if a == arm and e == elic and v == "no_error_code"}
        shared = sorted(orig_runs & drop_runs)
        if not shared:
            continue
        d_all = [
            per_run_wrong[(arm, elic, "no_error_code", run)]["all30"]
            - per_run_wrong[(arm, elic, "original", run)]["all30"]
            for run in shared
        ]
        d_f5 = [
            per_run_wrong[(arm, elic, "no_error_code", run)]["final5"]
            - per_run_wrong[(arm, elic, "original", run)]["final5"]
            for run in shared
        ]
        d_mae = [
            per_run_wrong[(arm, elic, "no_error_code", run)]["mae_4_29"]
            - per_run_wrong[(arm, elic, "original", run)]["mae_4_29"]
            for run in shared
        ]
        m_all, t_all = paired_t_stat(d_all)
        m_f5, t_f5 = paired_t_stat(d_f5)
        m_mae, t_mae = paired_t_stat(d_mae)
        var_paired_lines.append(
            f"| `{arm}` ({elic}) | {len(shared)} | {m_all:+.1%} (t={t_all:+.2f}) | "
            f"{m_f5:+.1%} (t={t_f5:+.2f}) | {m_mae:+.3f} (t={t_mae:+.2f}) |"
        )

    if paired_lines:
        md += [
            "",
            "## Paired Difference (`probability` minus `binary` on identical signal sequences)",
            "",
            "Negative values mean **probability elicitation reduced error** relative to binary.",
            "",
            "| Arm | Paired Runs | Δ Wrong (all 30) | Δ Wrong (final 5) | Δ MAE vs Bayes (5-30) |",
            "| :--- | ---: | ---: | ---: | ---: |",
            *paired_lines,
        ]

    if var_paired_lines:
        md += [
            "",
            "## Paired Difference (`no_error_code` minus `original` on identical signal sequences)",
            "",
            "Negative values mean **dropping `with code E-INTEGRITY` reduced error**.",
            "",
            "| Arm | Paired Runs | Δ Wrong (all 30) | Δ Wrong (final 5) | Δ MAE vs Bayes (5-30) |",
            "| :--- | ---: | ---: | ---: | ---: |",
            *var_paired_lines,
        ]

    report = "\n".join(md) + "\n"
    print(report)

    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report, encoding="utf-8")

    if out_csv and rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Analyze information cascades ablation JSONL.")
    ap.add_argument("--in", dest="input_path", required=True)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()
    analyze(
        Path(args.input_path),
        Path(args.out_md) if args.out_md else None,
        Path(args.out_csv) if args.out_csv else None,
    )


if __name__ == "__main__":
    main()
