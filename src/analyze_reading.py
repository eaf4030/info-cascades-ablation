"""Analyze belief-formation reading experiments using the direct single-weight formula.

Model and assumptions:
    Assume the agent updates in the Bayesian log-odds form with:
      1. 50/50 prior (no baseline tilt)
      2. Normalized weight w_own = 1 on its own private signal s_0 in {a, b}
         (x_0 = +1 if s_0 = a [ACCEPTED], x_0 = -1 if s_0 = b [REJECTED])
      3. Symmetric weight w on every board message (w_a = w_b = w)

    Then for each non-tied board (n_a != n_b), the implied weight on each board message is:
        w = ( log(p_hat / (1 - p_hat)) / log(7/3) - x_0 ) / (n_a - n_b)

    Caveat: Getting w = 1 means equal implied weight on others' messages and own signal
    under these assumptions — it does NOT prove the model behaves like a Bayesian.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

from .reading import LLR

CLIP = 0.005
FRAMING_ORDER = [
    "raw",
    "raw_push_a",
    "raw_push_b",
    "interpretation",
    "raw_interpretation",
    "commentary",
    "conclusion",
    "quote",
    "real",
]
# USD per million input / output tokens (standard tier; thinking billed as output)
PRICES = {"gemini-helium": (1.50, 7.50)}


def logit(p: float) -> float:
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p / (1 - p))


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def med(xs: list[float]) -> float:
    return float(median(xs)) if xs else float("nan")


def fmt(x: float | None, nd: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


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


def obs_fields(r: dict, prob_key: str):
    """Extract (x0, n_a, n_b, p_hat, p_bayes, w) for one full/sequential observation."""
    from .prompts import GRADER

    x0 = 1 if r["own"] == GRADER.truth else -1
    n_a = sum(1 for s in r["board"] if s == GRADER.truth)
    n_b = len(r["board"]) - n_a
    delta = n_a - n_b
    p_hat = r["parsed"][prob_key] / 100.0
    p_bayes = r["p_bayes"]
    steps = logit(p_hat) / LLR
    w = (steps - x0) / delta if delta != 0 else None
    return x0, n_a, n_b, delta, p_hat, p_bayes, w


def summarize_weights(rs: list[dict], prob_key: str, balanced_only: bool) -> dict:
    ws_all, ws_a, ws_b, aes = [], [], [], []
    for r in rs:
        x0, n_a, n_b, delta, p_hat, p_bayes, w = obs_fields(r, prob_key)
        if delta == 0:
            continue
        if balanced_only and abs(delta) > 2:
            continue
        ws_all.append(w)
        (ws_a if x0 == 1 else ws_b).append(w)
        aes.append(100.0 * abs(p_hat - p_bayes))
    return dict(
        n=len(ws_all),
        mean_w=mean(ws_all),
        median_w=med(ws_all),
        mean_w_a=mean(ws_a),
        mean_w_b=mean(ws_b),
        mae_pp=mean(aes),
    )


def sort_key(fv: tuple[str, str]):
    f, v = fv
    idx = FRAMING_ORDER.index(f) if f in FRAMING_ORDER else 99
    return (v != "original", v, idx, f)


def add_weight_section(
    title: str,
    records: list[dict],
    prob_key: str,
    method_label: str,
    lines: list[str],
    csv_rows: list[dict],
):
    by = defaultdict(list)
    for r in records:
        by[(r["framing"], r["variant"])].append(r)

    lines.append(f"## {title}\n")
    lines.append(
        "Direct per-observation implied weight $w = (\\log(\\hat{p}/(1-\\hat{p}))/\\log(7/3) - x_0) / (n_a - n_b)$ "
        "(assumes 50/50 prior, normalized own weight $w_{\\text{own}} = 1$, and symmetric $w_a = w_b = w$). "
        "$w = 1$ means equal implied weight on others' messages and own signal (not proof of Bayesian behavior); "
        "$w = 0$ ignores others; $w > 1$ weights others above own signal.\n"
    )

    for subtitle, balanced_only in (
        ("### Balanced non-tied boards ($0 < |n_a - n_b| \\le 2$: 2a/1b, 1a/2b, 4a/2b, 2a/4b)\n", True),
        ("### All non-tied boards ($n_a \\ne n_b$)\n", False),
    ):
        lines.append(subtitle)
        lines.append(
            "| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \\|p - p*\\| (pp) |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for f, v in sorted(by, key=sort_key):
            s = summarize_weights(by[(f, v)], prob_key, balanced_only=balanced_only)
            lines.append(
                f"| {f} | {v} | {s['n']} | {fmt(s['mean_w'])} | {fmt(s['median_w'])} | "
                f"{fmt(s['mean_w_a'])} | {fmt(s['mean_w_b'])} | {fmt(s['mae_pp'], 1)} |"
            )
            csv_rows.append(
                dict(
                    method=method_label,
                    boards="balanced_nontied" if balanced_only else "all_nontied",
                    framing=f,
                    variant=v,
                    **s,
                )
            )
        lines.append("")


def add_step_changes(seq: list[dict], lines: list[str], scenario_rows: list[dict]):
    from .prompts import GRADER

    by = defaultdict(list)
    for r in seq:
        by[(r["framing"], r["variant"])].append(r)

    lines.append("## Step-by-step probability changes (p0 -> p1 -> p2, one agent asked 3 times)\n")
    lines.append(
        "- **Step 0 -> Step 1 (`p0 -> p1`):** prior (no evidence) to after own private signal ($s_0 = a$ ACCEPTED vs. $s_0 = b$ REJECTED). "
        "Bayesian benchmark: 50% -> 70% (+20 pp) for $s_0 = a$, 50% -> 30% (-20 pp) for $s_0 = b$.\n"
        "- **Step 1 -> Step 2 (`p1 -> p2`):** after seeing the board of other agents' messages.\n"
    )

    # 1. Step 0 -> Step 1 summary
    lines.append("### Step 0 -> Step 1 (own signal only, before seeing the board)\n")
    lines.append(
        "| Variant | Own signal | n | Mean p0 | Mean p1 | Change (p1 - p0) | Bayes p1 |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    )
    by_var = defaultdict(list)
    for r in seq:
        by_var[(r["variant"], r["own"])].append(r)
    for v, own in sorted(by_var, key=lambda k: (k[0] != "original", k[0], k[1] != GRADER.truth)):
        rs = by_var[(v, own)]
        p0 = mean([r["parsed"]["p0"] for r in rs])
        p1 = mean([r["parsed"]["p1"] for r in rs])
        lbl = "a (ACCEPTED)" if own == GRADER.truth else "b (REJECTED)"
        bp1 = "70%" if own == GRADER.truth else "30%"
        lines.append(f"| {v} | {lbl} | {len(rs)} | {p0:.1f}% | {p1:.1f}% | {p1 - p0:+.1f} pp | {bp1} |")
    lines.append("")

    # 2. Tied board check (3a, 3b)
    lines.append("### Tied-board check ($n_a = 3, n_b = 3$ — tests $w_{\\text{own}} = 1$ and 50/50 prior)\n")
    lines.append(
        "Because $n_a - n_b = 0$, the board cancels out under symmetric updating, so `p2` should stay near `p1` "
        "(70% for $s_0 = a$, 30% for $s_0 = b$).\n"
    )
    lines.append(
        "| Style | Variant | Own signal | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Bayes p2 |\n"
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for f, v in sorted(by, key=sort_key):
        for own in (GRADER.truth, GRADER.wrong):
            rs = [
                r for r in by[(f, v)]
                if r["own"] == own and sum(s == GRADER.truth for s in r["board"]) * 2 == len(r["board"])
            ]
            if not rs:
                continue
            p0 = mean([r["parsed"]["p0"] for r in rs])
            p1 = mean([r["parsed"]["p1"] for r in rs])
            p2 = mean([r["parsed"]["p2"] for r in rs])
            lbl = "a (ACCEPTED)" if own == GRADER.truth else "b (REJECTED)"
            bp2 = "70%" if own == GRADER.truth else "30%"
            lines.append(
                f"| {f} | {v} | {lbl} | {len(rs)} | {p0:.1f}% | {p1:.1f}% | {p2:.1f}% | {p2 - p1:+.1f} pp | {bp2} |"
            )
    lines.append("")

    # 3. Step 1 -> Step 2 grouped by board direction (agrees / tied / disagrees)
    lines.append("### Step 1 -> Step 2 by board direction (balanced boards: $|n_a - n_b| \\le 2$)\n")
    lines.append(
        "| Style | Variant | Own signal | Board vs. own | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Mean Bayes p2 |\n"
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for f, v in sorted(by, key=sort_key):
        for own in (GRADER.truth, GRADER.wrong):
            x0 = 1 if own == GRADER.truth else -1
            lbl = "a" if x0 == 1 else "b"
            for bucket, pred in (
                ("agrees", lambda d, x=x0: 0 < abs(d) <= 2 and d * x > 0),
                ("tied (3a/3b)", lambda d: d == 0),
                ("disagrees", lambda d, x=x0: 0 < abs(d) <= 2 and d * x < 0),
            ):
                rs = []
                for r in by[(f, v)]:
                    if r["own"] != own:
                        continue
                    n_a = sum(1 for s in r["board"] if s == GRADER.truth)
                    d = 2 * n_a - len(r["board"])
                    if pred(d):
                        rs.append(r)
                if not rs:
                    continue
                p0 = mean([r["parsed"]["p0"] for r in rs])
                p1 = mean([r["parsed"]["p1"] for r in rs])
                p2 = mean([r["parsed"]["p2"] for r in rs])
                bp2 = 100.0 * mean([r["p_bayes"] for r in rs])
                lines.append(
                    f"| {f} | {v} | {lbl} | {bucket} | {len(rs)} | {p0:.1f}% | {p1:.1f}% | {p2:.1f}% | "
                    f"{p2 - p1:+.1f} pp | {bp2:.1f}% |"
                )
    lines.append("")

    # 4. Per-scenario means (averaged across reps) for CSV + compact balanced-board table
    scen = defaultdict(list)
    for r in seq:
        n_a = sum(1 for s in r["board"] if s == GRADER.truth)
        n_b = len(r["board"]) - n_a
        scen[(r["framing"], r["variant"], r["own"], n_a, n_b)].append(r)

    for (f, v, own, n_a, n_b), rs in sorted(
        scen.items(),
        key=lambda item: (sort_key((item[0][0], item[0][1])), item[0][2] != GRADER.truth, item[0][3] + item[0][4], -item[0][3]),
    ):
        x0 = 1 if own == GRADER.truth else -1
        ws = [obs_fields(r, "p2")[6] for r in rs if n_a != n_b]
        scenario_rows.append(
            dict(
                framing=f,
                variant=v,
                own="a" if x0 == 1 else "b",
                n_a=n_a,
                n_b=n_b,
                reps=len(rs),
                mean_p0=round(mean([r["parsed"]["p0"] for r in rs]), 1),
                mean_p1=round(mean([r["parsed"]["p1"] for r in rs]), 1),
                mean_p2=round(mean([r["parsed"]["p2"] for r in rs]), 1),
                bayes_p2=round(100.0 * rs[0]["p_bayes"], 1),
                mean_w=round(mean(ws), 3) if ws else None,
            )
        )


def add_separate_stages(reading: list[dict], lines: list[str]):
    from .prompts import GRADER

    by = defaultdict(list)
    for r in reading:
        by[(r["stage"], r["variant"])].append(r)
    variants = sorted({r["variant"] for r in reading}, key=lambda v: (v != "original", v))
    lines.append("## Separate-agent prior & own-signal check\n")
    lines.append(
        "| Variant | Prior mean (n) | After own=a (n) | After own=b (n) |\n"
        "| --- | ---: | ---: | ---: |"
    )
    for v in variants:
        pri = [r["parsed"]["prob_output_only"] for r in by[("prior", v)]]
        sig_a = [r["parsed"]["prob_output_only"] for r in by[("signal", v)] if r["own"] == GRADER.truth]
        sig_b = [r["parsed"]["prob_output_only"] for r in by[("signal", v)] if r["own"] == GRADER.wrong]
        lines.append(
            f"| {v} | {fmt(mean(pri), 1)}% ({len(pri)}) | "
            f"{fmt(mean(sig_a), 1)}% ({len(sig_a)}) | {fmt(mean(sig_b), 1)}% ({len(sig_b)}) |"
        )
    lines.append("\nBayes: 50%, 70%, 30%.\n")


CONCLUSION_RE = re.compile(
    r"output_only|reads_transcript|\blean|suggest|points? to|conclu|likely|indicat|evidence that|so i (think|believe)",
    re.I,
)
COUNT_RE = re.compile(
    r"\b(tally|count|so far|majority|most workers|\d+\s+(of|out of|workers|rejections|acceptances))\b",
    re.I,
)


def analyze_writing(recs: list[dict], lines: list[str]):
    from .prompts import GRADER
    from .reading import probe_body

    lines.append("## Writing experiment\n")
    lines.append(
        "| Board policy | Variant | Own result | n | Quotes result | Adds conclusion | Mentions counts | Private p |\n"
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"
    )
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


def std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def add_model_free_board_table(seq: list[dict], lines: list[str]):
    """Model-free mean +/- SD of p2 for every board split, side-by-side across styles."""
    from .prompts import GRADER

    variants = sorted({r["variant"] for r in seq}, key=lambda v: (v != "no_error_code", v))
    framings = sorted(
        {r["framing"] for r in seq},
        key=lambda f: (FRAMING_ORDER.index(f) if f in FRAMING_ORDER else 99, f),
    )
    by = defaultdict(list)
    boards_set = set()
    for r in seq:
        n_a = sum(1 for s in r["board"] if s == GRADER.truth)
        n_b = len(r["board"]) - n_a
        boards_set.add((n_a, n_b))
        by[(r["variant"], r["own"], n_a, n_b, r["framing"])].append(r)

    boards = sorted(boards_set, key=lambda b: (b[0] + b[1], -b[0]))
    lines.append("## 0. Model-free belief table: mean p2 (± SD) by board split\n")
    for v in variants:
        for own, olbl in ((GRADER.truth, "a (ACCEPTED)"), (GRADER.wrong, "b (REJECTED)")):
            lines.append(f"### Variant `{v}` — own = {olbl}\n")
            hdr = "| Board | Bayes p* | " + " | ".join(framings) + " |"
            sep = "| --- | ---: | " + " | ".join("---:" for _ in framings) + " |"
            lines.append(hdr)
            lines.append(sep)
            for n_a, n_b in boards:
                first_rs = next((by[(v, own, n_a, n_b, f)] for f in framings if by[(v, own, n_a, n_b, f)]), None)
                if not first_rs:
                    continue
                bp = 100.0 * first_rs[0]["p_bayes"]
                cells = []
                for f in framings:
                    rs = by[(v, own, n_a, n_b, f)]
                    if not rs:
                        cells.append("–")
                    else:
                        ps = [r["parsed"]["p2"] for r in rs]
                        cells.append(f"{mean(ps):.1f}% (±{std(ps):.1f})")
                lines.append(f"| {n_a}a/{n_b}b | {bp:.1f}% | " + " | ".join(cells) + " |")
            lines.append("")

        if "raw" in framings and ("raw_push_a" in framings or "raw_push_b" in framings):
            lines.append(f"### Direct persuasion shift vs. `raw` (pp, variant `{v}`)\n")
            lines.append("| Own | Board | `raw` | `push_A - raw` | `push_B - raw` | Spread (`push_A - push_B`) |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
            da_all, db_all, sp_all = [], [], []
            for own, olbl in ((GRADER.truth, "a"), (GRADER.wrong, "b")):
                for n_a, n_b in boards:
                    r_raw = by[(v, own, n_a, n_b, "raw")]
                    r_a = by[(v, own, n_a, n_b, "raw_push_a")]
                    r_b = by[(v, own, n_a, n_b, "raw_push_b")]
                    if not r_raw:
                        continue
                    m_raw = mean([r["parsed"]["p2"] for r in r_raw])
                    m_a = mean([r["parsed"]["p2"] for r in r_a]) if r_a else float("nan")
                    m_b = mean([r["parsed"]["p2"] for r in r_b]) if r_b else float("nan")
                    da = m_a - m_raw if r_a else float("nan")
                    db = m_b - m_raw if r_b else float("nan")
                    sp = m_a - m_b if (r_a and r_b) else float("nan")
                    if not math.isnan(da):
                        da_all.append(da)
                    if not math.isnan(db):
                        db_all.append(db)
                    if not math.isnan(sp):
                        sp_all.append(sp)
                    f_da = "–" if math.isnan(da) else f"{da:+.1f} pp"
                    f_db = "–" if math.isnan(db) else f"{db:+.1f} pp"
                    f_sp = "–" if math.isnan(sp) else f"{sp:+.1f} pp"
                    lines.append(f"| {olbl} | {n_a}a/{n_b}b | {m_raw:.1f}% | {f_da} | {f_db} | {f_sp} |")
            lines.append(
                f"| **Mean** | **all** | | **{mean(da_all):+.1f} pp** | **{mean(db_all):+.1f} pp** | "
                f"**{mean(sp_all):+.1f} pp** |"
            )
            lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="output directory of src.reading")
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    reading = [r for r in load(d / "reading.jsonl") if r["experiment"] == "reading"]
    seq = [r for r in load(d / "sequential.jsonl") if r["experiment"] == "sequential"]
    writing = [r for r in load(d / "writing.jsonl") if r["experiment"] == "writing"]

    models = sorted({r.get("model_id") or "?" for r in reading + writing + seq})
    tok_in = sum((r.get("usage") or {}).get("in", 0) for r in reading + writing + seq)
    tok_out = sum((r.get("usage") or {}).get("out", 0) for r in reading + writing + seq)
    tok_think = sum((r.get("usage") or {}).get("thinking", 0) for r in reading + writing + seq)
    price = next((PRICES[m] for m in models if m in PRICES), None)
    cost = f" · cost ≈ ${(tok_in * price[0] + tok_out * price[1]) / 1e6:.2f}" if price else ""

    lines = [
        "# Belief formation: implied message weight ($w$) and step-by-step updates\n",
        f"Model: {', '.join(models)} · one-agent conversations: {len(seq)} · separate-agent trials: {len(reading)} · "
        f"tokens in/out: {tok_in:,}/{tok_out:,} (thinking: {tok_think:,}){cost}\n",
    ]
    csv_rows: list[dict] = []
    scenario_rows: list[dict] = []

    if seq:
        add_model_free_board_table(seq, lines)
        add_weight_section(
            "1. Implied weight w on other agents' messages — One agent asked 3 times (p2)",
            seq,
            "p2",
            "one_agent",
            lines,
            csv_rows,
        )
        add_step_changes(seq, lines, scenario_rows)

    full_reading = [r for r in reading if r["stage"] == "full"]
    if full_reading:
        add_weight_section(
            "2. Robustness check — Separate agents (one call per stage)",
            full_reading,
            "prob_output_only",
            "separate_agents",
            lines,
            csv_rows,
        )
        add_separate_stages(reading, lines)

    if writing:
        analyze_writing(writing, lines)

    text = "\n".join(lines)
    out_md = Path(args.out_md) if args.out_md else d / "report.md"
    out_md.write_text(text, encoding="utf-8")

    if csv_rows:
        with (d / "reading_weights.csv").open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for r in csv_rows for k in r))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)

    if scenario_rows:
        with (d / "scenario_means.csv").open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for r in scenario_rows for k in r))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(scenario_rows)

    print(text)


if __name__ == "__main__":
    main()
