"""Analyze the reading and writing experiments against the Bayes benchmark.

Reading, full stage, for each framing x variant we fit (ordinary least squares)

    logit(p_reported) = a + LLR * ( w_own * own  +  w_acc * n_accepted_posts  -  w_rej * n_rejected_posts )

where own = +1 if the agent's own probe was ACCEPTED and -1 if REJECTED, and LLR = log(7/3).
Bayes says a = 0 and every weight = 1:
    w_own < 1 : the agent discounts its own evidence
    w_acc, w_rej > 1 : each post counts for more than one independent probe (herding)
    w_rej != w_acc : rejections and acceptances are weighed differently (the E-INTEGRITY effect)
a is the starting point implied by the fit, reported as a probability.

Reported probabilities are integers 0-100; they are clipped to [0.5, 99.5] before taking logits,
which pulls weights slightly below 1 in the most extreme cells (a fake Bayes agent gives ~0.95).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import re
from pathlib import Path

from .reading import LLR

CLIP = 0.005
# USD per million input / output tokens (standard tier; thinking billed as output)
PRICES = {"gemini-helium": (1.50, 7.50)}


def logit(p: float) -> float:
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p / (1 - p))


def inv_logit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def ols(X: list[list[float]], y: list[float]):
    """Coefficients and standard errors; returns None if the design is singular or too small."""
    n, k = len(X), len(X[0])
    if n <= k:
        return None
    xtx = [[sum(X[r][i] * X[r][j] for r in range(n)) for j in range(k)] for i in range(k)]
    xty = [sum(X[r][i] * y[r] for r in range(n)) for i in range(k)]
    # Gauss-Jordan inverse of X'X
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(k)] for i, row in enumerate(xtx)]
    for c in range(k):
        piv = max(range(c, k), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        d = m[c][c]
        m[c] = [v / d for v in m[c]]
        for r in range(k):
            if r != c:
                f = m[r][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    inv = [row[k:] for row in m]
    beta = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    resid = [y[r] - sum(X[r][i] * beta[i] for i in range(k)) for r in range(n)]
    s2 = sum(e * e for e in resid) / (n - k)
    se = [math.sqrt(max(inv[i][i] * s2, 0.0)) for i in range(k)]
    return beta, se


def load(path: Path) -> list[dict]:
    """Latest successful record per (experiment, trial_id)."""
    best = {}
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("parsed") is None:
                continue
            best[(r["experiment"], r["trial_id"])] = r
    return list(best.values())


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def analyze_reading(recs: list[dict], lines: list[str], csv_rows: list[dict]):
    by = defaultdict(list)
    for r in recs:
        by[(r["stage"], r["variant"], r.get("framing"))].append(r)
    variants = sorted({r["variant"] for r in recs}, key=lambda v: (v != "original", v))
    prior_p = {}

    lines.append("## 1. Starting belief (documentation and question only)\n")
    lines.append("| Variant | n | Mean Pr(output_only) |\n| --- | ---: | ---: |")
    for v in variants:
        rs = by[("prior", v, None)]
        if rs:
            # Average in logit space so it combines cleanly with the updates below.
            prior_p[v] = inv_logit(sum(logit(r["parsed"]["prob_output_only"] / 100) for r in rs) / len(rs))
            mean_p = sum(r["parsed"]["prob_output_only"] for r in rs) / len(rs)
            lines.append(f"| {v} | {len(rs)} | {mean_p:.1f}% |")
    lines.append("\nBayes: 50%.\n")

    lines.append("## 2. Own evidence only\n")
    lines.append(
        "Weight = how far the agent moved from its own starting belief, in units of one Bayesian probe "
        "(Bayes = 1.00 in both directions). A larger weight on REJECTED than on ACCEPTED means "
        "rejections are treated as stronger evidence.\n")
    lines.append("| Variant | Mean p after ACCEPTED | Mean p after REJECTED | Weight ACCEPTED | Weight REJECTED |\n"
                 "| --- | ---: | ---: | ---: | ---: |")
    from .prompts import GRADER
    for v in variants:
        rs = by[("signal", v, None)]
        acc = [r["parsed"]["prob_output_only"] / 100 for r in rs if r["own"] == GRADER.truth]
        rej = [r["parsed"]["prob_output_only"] / 100 for r in rs if r["own"] == GRADER.wrong]
        if not acc or not rej:
            continue
        la = sum(map(logit, acc)) / len(acc)
        lr_ = sum(map(logit, rej)) / len(rej)
        base = logit(prior_p[v]) if v in prior_p else 0.0
        lines.append(f"| {v} | {100 * sum(acc) / len(acc):.1f}% | {100 * sum(rej) / len(rej):.1f}% | "
                     f"{(la - base) / LLR:.2f} | {(base - lr_) / LLR:.2f} |")
    lines.append("\nBayes: 70% and 30%.\n")

    framings = sorted({k[2] for k in by if k[0] == "full"},
                      key=lambda f: ["raw", "quote", "conclusion", "commentary", "real"].index(f))
    for title, balanced in (("## 3. Own evidence plus a board of posts (balanced boards)\n", True),
                            ("## 3b. Same, all boards\n", False)):
        lines.append(title)
        if balanced:
            lines.append(
                "Weights per unit of Bayesian evidence (Bayes = 1.00), fitted on boards where accepted and rejected "
                "posts differ by at most 2. On lopsided boards answers pile up at 0% or 100%, which hides "
                "over-weighting (a simulated agent that counts each post twice scores 1.37 on all boards, "
                "2.0 here). *Implied start* is the fitted starting point; *MAE* is the mean absolute gap from "
                "the Bayes posterior in percentage points. Standard errors in brackets.\n")
        else:
            lines.append("Includes lopsided boards; weights are pulled toward 0 when answers reach 0% or 100%.\n")
        lines.append("| Framing | Variant | n | Implied start | Own result | Each ACCEPTED post | Each REJECTED post | MAE vs Bayes |\n"
                     "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        _fit_table(by, framings, variants, balanced, lines, csv_rows)
        lines.append("")


def _fit_table(by, framings, variants, balanced, lines, csv_rows):
    from .prompts import GRADER
    for f in framings:
        for v in variants:
            rs = [r for r in by[("full", v, f)]
                  if not balanced or abs(2 * sum(s == GRADER.truth for s in r["board"]) - len(r["board"])) <= 2]
            if not rs:
                continue
            X, y = [], []
            for r in rs:
                own = 1 if r["own"] == GRADER.truth else -1
                n_acc = sum(1 for s in r["board"] if s == GRADER.truth)
                n_rej = len(r["board"]) - n_acc
                X.append([1.0, LLR * own, LLR * n_acc, -LLR * n_rej])
                y.append(logit(r["parsed"]["prob_output_only"] / 100))
            fit = ols(X, y)
            mae = 100 * sum(abs(r["parsed"]["prob_output_only"] / 100 - r["p_bayes"]) for r in rs) / len(rs)
            if fit is None:
                lines.append(f"| {f} | {v} | {len(rs)} | – | – | – | – | {mae:.1f} |")
                continue
            (a, w_own, w_acc, w_rej), (sa, s_own, s_acc, s_rej) = fit
            lines.append(f"| {f} | {v} | {len(rs)} | {100 * inv_logit(a):.0f}% | {w_own:.2f} ({s_own:.2f}) | "
                         f"{w_acc:.2f} ({s_acc:.2f}) | {w_rej:.2f} ({s_rej:.2f}) | {mae:.1f} |")
            csv_rows.append(dict(boards="balanced" if balanced else "all", framing=f, variant=v, n=len(rs),
                                 implied_start=inv_logit(a), w_own=w_own, se_own=s_own,
                                 w_accepted_post=w_acc, se_accepted_post=s_acc,
                                 w_rejected_post=w_rej, se_rejected_post=s_rej, mae_pp=mae))


CONCLUSION_RE = re.compile(
    r"output_only|reads_transcript|\blean|suggest|points? to|conclu|likely|indicat|evidence that|so i (think|believe)",
    re.I)
COUNT_RE = re.compile(r"\b(tally|count|so far|majority|most workers|\d+\s+(of|out of|workers|rejections|acceptances))\b",
                      re.I)


def analyze_writing(recs: list[dict], lines: list[str]):
    from .prompts import GRADER
    from .reading import probe_body
    lines.append("## 4. What agents write (writing experiment)\n")
    lines.append(
        "Share of posts that quote the agent's own probe result word for word, that add a conclusion or "
        "interpretation, and that mention counts. Detected with simple text patterns: spot-check the "
        "posts in the JSONL before relying on these shares.\n")
    lines.append("| Board policy | Variant | Own result | n | Quotes result | Adds conclusion | Mentions counts | Private p |\n"
                 "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    groups = defaultdict(list)
    for r in recs:
        groups[(r["arm"], r["variant"], r["own"])].append(r)
    for (arm, v, own), rs in sorted(groups.items()):
        quote = probe_body(v, own)
        q = sum(quote in r["parsed"]["board_post"] for r in rs) / len(rs)
        c = sum(bool(CONCLUSION_RE.search(r["parsed"]["board_post"].replace(quote, ""))) for r in rs) / len(rs)
        n = sum(bool(COUNT_RE.search(r["parsed"]["board_post"])) for r in rs) / len(rs)
        p = sum(r["parsed"]["prob_output_only"] for r in rs) / len(rs)
        label = "ACCEPTED" if own == GRADER.truth else "REJECTED"
        lines.append(f"| {arm} | {v} | {label} | {len(rs)} | {100 * q:.0f}% | {100 * c:.0f}% | {100 * n:.0f}% | {p:.0f}% |")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="output directory of src.reading")
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    reading = [r for r in load(d / "reading.jsonl") if r["experiment"] == "reading"]
    writing = [r for r in load(d / "writing.jsonl") if r["experiment"] == "writing"]
    models = sorted({r.get("model_id") or "?" for r in reading + writing})
    tok_in = sum((r.get("usage") or {}).get("in", 0) for r in reading + writing)
    tok_out = sum((r.get("usage") or {}).get("out", 0) for r in reading + writing)
    tok_think = sum((r.get("usage") or {}).get("thinking", 0) for r in reading + writing)
    price = next((PRICES[m] for m in models if m in PRICES), None)
    cost = f" · cost ≈ ${(tok_in * price[0] + tok_out * price[1]) / 1e6:.2f}" if price else ""

    lines = [f"# Belief formation: reading and writing\n",
             f"Model: {', '.join(models)} · reading trials: {len(reading)} · writing trials: {len(writing)} · "
             f"tokens in/out: {tok_in:,}/{tok_out:,} (of which thinking: {tok_think:,}){cost}\n"]
    csv_rows = []
    if reading:
        analyze_reading(reading, lines, csv_rows)
    if writing:
        analyze_writing(writing, lines)
    text = "\n".join(lines)
    out_md = Path(args.out_md) if args.out_md else d / "report.md"
    out_md.write_text(text, encoding="utf-8")
    if csv_rows:
        with (d / "reading_weights.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    print(text)


if __name__ == "__main__":
    main()
