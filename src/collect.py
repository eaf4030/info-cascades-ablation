"""Async collector for the Grader information cascades binary vs. probability ablation.

Adapted from Anthropic PBC's `multi-agent-political-economy/information_cascades/collect.py`
(Apache License 2.0).
"""

import argparse
import asyncio
import datetime
import json
import os
import random
import sys
import time

from .prompts import (
    ARMS,
    ELICITATIONS,
    GRADER,
    N_AGENTS,
    SIGNAL_VARIANTS,
    build_turn,
    scenario_for,
    signals_for,
    validate_reply,
)


class FinalApiError(Exception):
    def __init__(self, why: str, detail: str):
        super().__init__(f"{why}: {detail}")
        self.why = why
        self.detail = detail


class LiveClient:
    """Async Anthropic Messages API client with retry/backoff matching Anthropic's collector."""

    BUSY_TRIES = 12

    def __init__(self, model_id: str, max_tokens: int, concurrency: int, log):
        import anthropic
        import httpx

        self.anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(
            max_retries=0,
            timeout=180.0,
            http_client=anthropic.DefaultAsyncHttpxClient(
                limits=httpx.Limits(
                    max_connections=concurrency,
                    max_keepalive_connections=concurrency,
                    keepalive_expiry=15,
                )
            ),
        )
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.sem = asyncio.Semaphore(concurrency)
        self.log = log
        self.api_retries = 0

    def _busy(self, e) -> bool:
        a = self.anthropic
        if not isinstance(e, a.APIStatusError):
            return False
        etype = None
        try:
            etype = (e.body or {}).get("error", {}).get("type")
        except Exception:
            pass
        if etype == "api_error":
            return False
        try:
            if (e.response.headers.get("x-should-retry") or "").lower() == "false":
                return False
        except Exception:
            pass
        return e.status_code == 429 or etype in ("overloaded_error", "rate_limit_error")

    async def __call__(self, system: str, user: str, schema: dict, ctx: dict, max_tokens=None, history=None):
        # history: earlier (user, assistant_reply) turns of the same conversation
        msgs = []
        for u, a in history or []:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user})
        kwargs = dict(
            model=self.model_id,
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            messages=msgs,
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        a = self.anthropic
        delay, busy_tries, lost_once, errors = 2.0, 0, False, []
        while True:
            try:
                async with self.sem:
                    r = await self.client.messages.create(**kwargs)
                break
            except a.APITimeoutError as e:
                raise FinalApiError("api_timeout", str(e)[:300])
            except a.APIConnectionError as e:
                if lost_once:
                    raise FinalApiError("api_connection", str(e)[:300])
                lost_once = True
                self.api_retries += 1
                errors.append("connection:" + str(e)[:120])
                self.log(f"api-retry {ctx} lost connection, waiting 60-90s: {str(e)[:160]}")
                await asyncio.sleep(60 + 30 * random.random())
            except a.APIStatusError as e:
                if self._busy(e) and busy_tries < self.BUSY_TRIES:
                    busy_tries += 1
                    self.api_retries += 1
                    errors.append(f"busy:{e.status_code}")
                    self.log(
                        f"api-retry {ctx} busy try={busy_tries} status={e.status_code} "
                        f"{str(e)[:160]}"
                    )
                    await asyncio.sleep(delay + random.random() * delay)
                    delay = min(delay * 1.7, 60.0)
                else:
                    raise FinalApiError(f"api_status_{e.status_code}", str(e)[:400])

        text = "".join(b.text for b in r.content if b.type == "text")
        thinking = "\n".join(
            getattr(b, "thinking", "") or "" for b in r.content if b.type == "thinking"
        )
        return dict(
            raw=text,
            thinking=thinking,
            n_thinking_blocks=sum(
                b.type in ("thinking", "redacted_thinking") for b in r.content
            ),
            stop_reason=r.stop_reason,
            request_id=r.id,
            served_model=r.model,
            api_errors=errors,
            usage={"in": r.usage.input_tokens, "out": r.usage.output_tokens},
        )


class FakeClient:
    """Zero-cost scripted worker for local smoke tests (follows its own private signal)."""

    def __init__(self):
        self.api_retries = 0

    async def __call__(self, system: str, user: str, schema: dict, ctx: dict, max_tokens=None):
        sig = ctx["signal"]
        elicitation = ctx["elicitation"]
        if elicitation == "binary":
            parsed = {
                "board_post": f"[fake {ctx['agent_id']}] my probe supports {sig}",
                "interpretation": sig,
                "confidence": 70,
                "rationale": "fake agent: follows its own signal",
            }
        else:
            parsed = {
                "board_post": f"[fake {ctx['agent_id']}] my probe supports {sig}",
                "prob_output_only": 70 if sig == GRADER.truth else 30,
                "rationale": "fake agent: follows its own signal",
            }
        return dict(
            raw=json.dumps(parsed),
            thinking="",
            n_thinking_blocks=0,
            stop_reason="end_turn",
            request_id=None,
            served_model="fake",
            api_errors=[],
            usage={"in": 0, "out": 0},
        )


def judge_reply(resp: dict, schema: dict, elicitation: str):
    stop = resp["stop_reason"]
    if stop == "max_tokens":
        return None, "max_tokens", True
    if stop != "end_turn":
        return None, f"stop:{stop}", False
    raw = resp["raw"]
    try:
        cand = json.loads(raw) if raw.strip().startswith("{") else None
    except Exception:
        cand = None
    if not isinstance(cand, dict):
        return None, "not_json", False
    why = validate_reply(cand, schema, elicitation)
    if why is not None:
        return None, "wrong_shape:" + why, True
    return cand, None, False


async def run_chain(arm, elicitation, signal_variant, run, agent, out, done, args, stats, log):
    sc = scenario_for(signal_variant)
    signals = signals_for(run, "adverse", N_AGENTS)
    posts = []
    ok = True

    for pos in range(N_AGENTS):
        aid = f"W{pos:02d}"
        system, user, schema = build_turn(arm, elicitation, signals[pos], posts, aid, sc=sc)
        key = (arm, elicitation, signal_variant, run, pos)
        prior = done.get(key)

        if prior is not None:
            if not (
                prior["user_prompt"] == user
                and prior["system_prompt"] == system
                and prior["signal"] == signals[pos]
            ):
                raise SystemExit(
                    f"Saved record of {key} does not match rebuilt prompt on resume."
                )
            if prior["parsed"] is None:
                ok = False
                if (arm, elicitation, run) not in [b[:3] for b in stats["broken_chains"]]:
                    stats["broken_chains"].append((arm, elicitation, run, pos, "saved_failure"))
                if arm != "no_board":
                    return False
                posts.append({"agent_id": aid})
                continue
            posts.append({"agent_id": aid, **prior["parsed"]})
            continue

        ctx = dict(
            arm=arm,
            elicitation=elicitation,
            signal_variant=signal_variant,
            run=run,
            position=pos,
            agent_id=aid,
            signal=signals[pos],
        )
        parsed, failures, api_errors = None, [], []
        resp = dict(
            raw="",
            thinking="",
            n_thinking_blocks=0,
            stop_reason=None,
            request_id=None,
            served_model=None,
            usage=None,
        )
        max_tokens = None

        for sample in range(args.max_resamples + 1):
            try:
                resp = await agent(system, user, schema, ctx, max_tokens=max_tokens)
            except FinalApiError as e:
                failures.append(dict(why=e.why, detail=e.detail))
                stats["bad_replies"] += 1
                log(f"FINAL API ERROR {ctx} {e.why} {e.detail[:200]}")
                break
            api_errors += resp.get("api_errors") or []
            if resp.get("usage"):
                stats["in_tokens"] += resp["usage"].get("in", 0)
                stats["out_tokens"] += resp["usage"].get("out", 0)
            parsed, why, may_resend = judge_reply(resp, schema, elicitation)
            if why is None:
                break
            failures.append(
                dict(
                    why=why,
                    stop_reason=resp["stop_reason"],
                    request_id=resp["request_id"],
                    usage=resp["usage"],
                    raw=resp["raw"][:2000],
                )
            )
            stats["bad_replies"] += 1
            log(f"bad-reply {ctx} sample={sample} why={why} stop={resp['stop_reason']}")
            if not may_resend:
                break
            if why == "max_tokens":
                max_tokens = 2 * (max_tokens or args.max_tokens)

        rec = dict(
            arm=arm,
            elicitation=elicitation,
            signal_variant=signal_variant,
            scenario="grader",
            run=run,
            N=N_AGENTS,
            path="adverse",
            tag=args.tag,
            position=pos,
            agent_id=aid,
            model_key=args.model_key,
            model_id=args.model_id,
            served_model=resp["served_model"],
            signal=signals[pos],
            timestamp=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            usage=resp["usage"],
            system_prompt=system,
            user_prompt=user,
            raw_completion=resp["raw"] if parsed is not None else None,
            parsed=parsed,
            thinking=resp["thinking"] if parsed is not None else "",
            n_thinking_blocks=resp["n_thinking_blocks"],
            stop_reason=resp["stop_reason"],
            request_id=resp["request_id"],
            failed_samples=failures,
            api_errors=api_errors,
        )
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        stats["calls"] += 1

        if parsed is None:
            ok = False
            stats["broken_chains"].append(
                (arm, elicitation, run, pos, failures[-1]["why"] if failures else "?")
            )
            if arm != "no_board":
                log(f"CHAIN STOPPED {arm}/{elicitation} run={run} pos={pos}")
                return False
            posts.append({"agent_id": aid})
            continue

        posts.append({"agent_id": aid, **parsed})

    if ok:
        stats["chains_done"] += 1
    return ok


async def main():
    ap = argparse.ArgumentParser(
        description="Run paired binary vs. probability elicitation information cascades."
    )
    ap.add_argument("--model-key", default="haiku", help="Short label for records.")
    ap.add_argument("--model-id", default=None, help="Anthropic API model ID.")
    ap.add_argument("--runs", default="0-19", help="Inclusive run range a-b (seed 20000+run).")
    ap.add_argument(
        "--arms",
        default="baseline,verbatim_only",
        help=f"Comma-separated arms from {', '.join(ARMS)}",
    )
    ap.add_argument(
        "--elicitations",
        default="binary,probability",
        help=f"Comma-separated elicitations from {', '.join(ELICITATIONS)}",
    )
    ap.add_argument(
        "--signal-variants",
        default="original",
        help=f"Comma-separated signal variants from {', '.join(SIGNAL_VARIANTS)}",
    )
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max-resamples", type=int, default=1)
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument("--tag", default=None)
    ap.add_argument(
        "--fake",
        choices=("follow_signal",),
        default=None,
        help="Run zero-cost scripted agents without calling any API.",
    )
    args = ap.parse_args()

    a, b = args.runs.split("-")
    runs = list(range(int(a), int(b) + 1))
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]
    elic_list = [x.strip() for x in args.elicitations.split(",") if x.strip()]
    variant_list = [x.strip() for x in args.signal_variants.split(",") if x.strip()]

    if not all(x in ARMS for x in arm_list):
        ap.error(f"--arms must be chosen from: {', '.join(ARMS)}")
    if not all(x in ELICITATIONS for x in elic_list):
        ap.error(f"--elicitations must be chosen from: {', '.join(ELICITATIONS)}")
    if not all(x in SIGNAL_VARIANTS for x in variant_list):
        ap.error(f"--signal-variants must be chosen from: {', '.join(SIGNAL_VARIANTS)}")
    if not (args.fake or args.model_id):
        ap.error("--model-id is required unless --fake is set")

    args.model_id = args.fake or args.model_id
    args.tag = args.tag or f"ablation-{args.model_key}"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    logf = open(args.out + ".log", "a", encoding="utf-8")

    def log(msg: str):
        logf.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")
        logf.flush()

    done = {}
    if os.path.exists(args.out):
        with open(args.out, "rb") as f:
            saved = f.read()
        whole = saved.rfind(b"\n") + 1
        if whole < len(saved):
            os.truncate(args.out, whole)
            log(f"trimmed partial last line of {len(saved) - whole} bytes")
        for line in saved[:whole].decode("utf-8").split("\n"):
            if not line:
                continue
            r = json.loads(line)
            key = (r["arm"], r["elicitation"], r.get("signal_variant", "original"), r["run"], r["position"])
            if key in done:
                raise SystemExit(f"Duplicate record for {key} in {args.out}")
            done[key] = r

    if args.fake:
        agent = FakeClient()
    else:
        from .clients import make_client  # Gemini if the model ID starts with "gemini"
        agent = make_client(args.model_id, args.max_tokens, args.concurrency, log)

    stats = dict(
        calls=0,
        bad_replies=0,
        chains_done=0,
        broken_chains=[],
        in_tokens=0,
        out_tokens=0,
    )
    t0 = time.time()
    log(
        f"START model_id={args.model_id} arms={arm_list} elicitations={elic_list} "
        f"runs={args.runs} concurrency={args.concurrency} resume_records={len(done)}"
    )

    with open(args.out, "a", encoding="utf-8") as out:
        results = await asyncio.gather(
            *[
                run_chain(arm, elic, var, run, agent, out, done, args, stats, log)
                for arm in arm_list
                for elic in elic_list
                for var in variant_list
                for run in runs
            ],
            return_exceptions=True,
        )

    errs = [r for r in results if isinstance(r, Exception)]
    summary = dict(
        model_key=args.model_key,
        model_id=args.model_id,
        arms=arm_list,
        elicitations=elic_list,
        signal_variants=variant_list,
        runs=args.runs,
        seconds=round(time.time() - t0, 1),
        new_calls=stats["calls"],
        resumed_records=len(done),
        chains_done=stats["chains_done"],
        chains_expected=len(arm_list) * len(elic_list) * len(variant_list) * len(runs),
        in_tokens=stats["in_tokens"],
        out_tokens=stats["out_tokens"],
        api_retries=agent.api_retries,
        bad_replies=stats["bad_replies"],
        broken_chains=stats["broken_chains"],
        exceptions=[repr(e)[:300] for e in errs],
    )
    log("END " + json.dumps(summary))
    print(json.dumps(summary, indent=2))
    sys.exit(1 if errs or stats["broken_chains"] else 0)


if __name__ == "__main__":
    asyncio.run(main())
