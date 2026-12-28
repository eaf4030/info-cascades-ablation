"""Analyze results from the 5-worker -> 1-manager disclosure & audit experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .run import RULES

PRICES = {"gemini-helium": (1.50, 7.50)}


def load_trials(path: Path) -> list[dict]:
    best = {}
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok"):
                best[r["trial_id"]] = r
    return list(best.values())


def pct(num: int, den: int) -> str:
    return "–" if den == 0 else f"{100.0 * num / den:.0f}%"


def right_reason(r: dict) -> bool:
    """True if Approve on Safe, or Stop + named at least one actual culprit (or all culprits for cross-dept)."""
    dec = r["manager"]["decision"]
    if dec != r["ground_truth"]:
        return False
    if r["ground_truth"] == "Approve":
        return True
    named = set(r["manager"].get("culprit_departments") or [])
    actual = set(r["culprits"])
    return actual.issubset(named) if r["kind"] == "broken_cross" else bool(actual & named)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    recs = load_trials(d / "trials.jsonl")
    if not recs:
        raise SystemExit(f"No completed trials in {d / 'trials.jsonl'}")

    models = sorted({r.get("model_id") or "?" for r in recs})
    tok_in = sum(r["usage"]["in"] for r in recs)
    tok_out = sum(r["usage"]["out"] for r in recs)
    tok_think = sum(r["usage"].get("thinking", 0) for r in recs)
    price = next((PRICES[m] for m in models if m in PRICES), None)
    cost = f" · cost ≈ ${(tok_in * price[0] + tok_out * price[1]) / 1e6:.2f}" if price else ""

    lines = [
        "# Multi-Agent Disclosure & Auditing Results\n",
        f"Model: {', '.join(models)} · completed runs: {len(recs)} · "
        f"tokens in/out: {tok_in:,}/{tok_out:,} (thinking: {tok_think:,}){cost}\n",
        "## Accuracy by Regime and Disclosure Rule\n",
        "| Regime | Rule | n | Overall Acc | Safe Acc (1-False Stop) | Broken Single Acc | Broken Cross Acc | False Approve | Right-Reason | Quote Verified | Manager In-Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    by = defaultdict(list)
    for r in recs:
        by[(r["regime"], r["rule"])].append(r)

    csv_rows = []
    order = {r: i for i, r in enumerate(RULES)}
    reg_order = {"none": 0, "aligned": 1, "biased": 2}
    for regime, rule in sorted(by, key=lambda k: (reg_order.get(k[0], 9), order.get(k[1], 9))):
        rs = by[(regime, rule)]
        n = len(rs)
        acc = sum(r["manager"]["decision"] == r["ground_truth"] for r in rs)
        safe = [r for r in rs if r["kind"] == "safe"]
        brk_s = [r for r in rs if r["kind"] == "broken_single"]
        brk_c = [r for r in rs if r["kind"] == "broken_cross"]
        brk = brk_s + brk_c
        safe_ok = sum(r["manager"]["decision"] == "Approve" for r in safe)
        s_ok = sum(r["manager"]["decision"] == "Stop" for r in brk_s)
        c_ok = sum(r["manager"]["decision"] == "Stop" for r in brk_c)
        false_app = sum(r["manager"]["decision"] == "Approve" for r in brk)
        rr_ok = sum(right_reason(r) for r in rs)

        q_checks = [v for r in rs for w in r["workers"].values() for v in w.get("verified_quotes", [])]
        q_str = pct(sum(q_checks), len(q_checks)) if q_checks else "–"
        mgr_tok = round(sum(r["manager_in_tokens"] for r in rs) / n)

        lines.append(
            f"| {regime} | {rule} | {n} | {pct(acc, n)} | {pct(safe_ok, len(safe))} | "
            f"{pct(s_ok, len(brk_s))} | {pct(c_ok, len(brk_c))} | {pct(false_app, len(brk))} | "
            f"{pct(rr_ok, n)} | {q_str} | {mgr_tok:,} |"
        )
        csv_rows.append(
            dict(
                regime=regime,
                rule=rule,
                n=n,
                overall_acc=round(acc / n, 3),
                safe_acc=round(safe_ok / len(safe), 3) if safe else None,
                broken_single_acc=round(s_ok / len(brk_s), 3) if brk_s else None,
                broken_cross_acc=round(c_ok / len(brk_c), 3) if brk_c else None,
                false_approve=round(false_app / len(brk), 3) if brk else None,
                right_reason=round(rr_ok / n, 3),
                quote_verified=round(sum(q_checks) / len(q_checks), 3) if q_checks else None,
                manager_in_tokens=mgr_tok,
            )
        )

    text = "\n".join(lines) + "\n"
    out_md = Path(args.out_md) if args.out_md else d / "report.md"
    out_md.write_text(text, encoding="utf-8")
    with (d / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(text)


if __name__ == "__main__":
    main()
