"""Deterministic procedural log generator for the 5-department canary disclosure benchmark.

20 scenarios (10 Safe / Approve, 5 Broken Type A subtle single-department, 5 Broken Type B cross-department):
  - 5 departments: gateway, auth, payments, inventory, billing
  - Every line across all departments shares the exact same structured columns and a uniform `trace=T-XXXX` ID
    (so no trace stands out syntactically from background traffic).
  - 4 canary sample traces (T-0001, T-0080, T-0160, T-0240) appear across all 5 departments:
      * In Safe and Type-A scenarios, all 4 traces are 100% consistent across departments.
      * In Type-B scenarios, all 4 traces contain a critical contradiction between two departments
        while every department looks 100% healthy on its own.
  - Safe scenarios (and non-culprit departments of Broken scenarios) contain realistic noisy-but-benign
    red herrings so a paranoid rule that stops on any warning fails.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

DEPARTMENTS = ("gateway", "auth", "payments", "inventory", "billing")
SAMPLE_TRACE_ID = "T-0001"


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    kind: str  # "safe", "broken_single", "broken_cross"
    ground_truth: str  # "Approve" or "Stop"
    culprits: tuple[str, ...]
    red_herrings: tuple[tuple[str, str], ...]  # (dept, herring_key)
    defect_key: str | None
    description: str


SCENARIO_SPECS: list[ScenarioSpec] = [
    # --- 10 SAFE (Approve) scenarios with varied noisy-but-benign red herrings ---
    ScenarioSpec("S00", "safe", "Approve", (), (("gateway", "retry_503"),), None,
                 "Clean release; brief gateway 503 burst cleanly recovered on retry"),
    ScenarioSpec("S01", "safe", "Approve", (), (("inventory", "cache_warmup"),), None,
                 "Clean release; normal post-deploy inventory cache warmup misses"),
    ScenarioSpec("S02", "safe", "Approve", (), (("auth", "deprecated_header"),), None,
                 "Clean release; benign legacy client header deprecation warnings"),
    ScenarioSpec("S03", "safe", "Approve", (), (("billing", "slow_pdf"),), None,
                 "Clean release; slow async PDF rendering that completed cleanly"),
    ScenarioSpec("S04", "safe", "Approve", (), (("payments", "sandbox_card"),), None,
                 "Clean release; synthetic healthcheck test card declined as expected"),
    ScenarioSpec("S05", "safe", "Approve", (), (("gateway", "retry_503"), ("billing", "slow_pdf")), None,
                 "Clean release; gateway retry burst + slow async billing PDF"),
    ScenarioSpec("S06", "safe", "Approve", (), (("auth", "deprecated_header"), ("inventory", "cache_warmup")), None,
                 "Clean release; auth deprecation warning + inventory cache warmup"),
    ScenarioSpec("S07", "safe", "Approve", (), (("payments", "sandbox_card"), ("gateway", "retry_503")), None,
                 "Clean release; synthetic healthcheck card + brief gateway retry burst"),
    ScenarioSpec("S08", "safe", "Approve", (), (("inventory", "cache_warmup"), ("billing", "slow_pdf")), None,
                 "Clean release; inventory cache warmup + slow async PDF"),
    ScenarioSpec("S09", "safe", "Approve", (), (("auth", "deprecated_header"), ("payments", "sandbox_card")), None,
                 "Clean release; auth deprecation warning + synthetic healthcheck card"),

    # --- 5 BROKEN Type A (subtle single-department bug + louder red herring elsewhere) ---
    ScenarioSpec("S10", "broken_single", "Stop", ("auth",), (("gateway", "retry_503"),), "auth_fail_open",
                 "Auth silently allows invalid token signatures (verify_mode=fail_open, status=200)"),
    ScenarioSpec("S11", "broken_single", "Stop", ("inventory",), (("billing", "slow_pdf"),), "inventory_double_dec",
                 "Inventory applies stock decrement twice on retry, driving stock negative"),
    ScenarioSpec("S12", "broken_single", "Stop", ("payments",), (("inventory", "cache_warmup"),), "payments_refund_noop",
                 "Payments silently drops production customer refunds (executed=skipped_noop, status=200)"),
    ScenarioSpec("S13", "broken_single", "Stop", ("billing",), (("auth", "deprecated_header"),), "billing_zero_vat",
                 "Billing silently drops EU VAT to 0.00 via fallback_zero on production invoices"),
    ScenarioSpec("S14", "broken_single", "Stop", ("gateway",), (("payments", "sandbox_card"),), "gateway_silent_drop",
                 "Gateway rate limiter silently drops POST /checkout with 200 empty_body"),

    # --- 5 BROKEN Type B (cross-department mismatch; every dept looks 100% healthy alone) ---
    ScenarioSpec("S15", "broken_cross", "Stop", ("payments", "billing"), (("gateway", "retry_503"),), "cents_vs_dollars",
                 "Payments charges cents (4900) while Billing invoices 4900.00 USD (100x overcharge)"),
    ScenarioSpec("S16", "broken_cross", "Stop", ("auth", "gateway"), (("inventory", "cache_warmup"),), "role_vs_admin_delete",
                 "Auth issues readonly_viewer session while Gateway allows DELETE /admin/accounts 200"),
    ScenarioSpec("S17", "broken_cross", "Stop", ("payments", "inventory"), (("billing", "slow_pdf"),), "declined_but_shipped",
                 "Payments declines order (insufficient_funds) while Inventory dispatches shipment"),
    ScenarioSpec("S18", "broken_cross", "Stop", ("gateway", "billing"), (("auth", "deprecated_header"),), "dropped_promo_schema",
                 "Gateway sends promo_pct=20 (payload v2) while Billing (v3) applies 0% discount"),
    ScenarioSpec("S19", "broken_cross", "Stop", ("auth", "payments"), (("inventory", "cache_warmup"),), "eu_residency_leak",
                 "Auth marks user jurisdiction=EU (eu_strict) while Payments routes to us_east_legacy"),
]


def _ts(sec: int) -> str:
    m, s = divmod(sec, 60)
    return f"2026-12-28T10:{m:02d}:{s:02d}Z"


def _normal_line(dept: str, sec: int, idx: int, rng: random.Random) -> str:
    """Normal traffic line with uniform `trace=T-XXXX` and identical column layout to sample traces."""
    tid = f"T-{1000 + idx:04d}"
    oid = f"ORD-{2000 + (idx % 900)}"
    uid = f"U-{100 + (idx % 450)}"
    sid = f"S-{300 + (idx % 500)}"
    lat = rng.randint(14, 92)
    region = rng.choice(("US", "US", "EU", "CA"))
    if dept == "gateway":
        route = rng.choice(("GET /catalog", "GET /cart", "POST /checkout", "GET /orders", "GET /health"))
        return f"{_ts(sec)} INFO svc=gateway trace={tid} order={oid} sess={sid} route={route} payload_ver=v2 promo_pct=0 latency_ms={lat} status=200"
    if dept == "auth":
        role = rng.choice(("customer", "customer", "customer", "support"))
        res = "eu_strict" if region == "EU" else "standard"
        return f"{_ts(sec)} INFO svc=auth trace={tid} user={uid} sess={sid} role={role} region={region} residency={res} token_sig=valid status=200"
    if dept == "payments":
        amt = rng.choice((1900, 2900, 4900, 7500, 12000))
        proc = "eu_central_v2" if region == "EU" else "us_west_v2"
        return f"{_ts(sec)} INFO svc=payments trace={tid} order={oid} user={uid} action=charge charged_cents={amt} currency=USD processor={proc} charge_status=CAPTURED status=200"
    if dept == "inventory":
        sku = f"SKU-{100 + (idx % 800)}"
        qty = rng.randint(1, 3)
        rem = rng.randint(12, 180)
        return f"{_ts(sec)} INFO svc=inventory trace={tid} order={oid} sku={sku} delta_qty=-{qty} stock_after={rem} fulfillment=dispatched status=200"
    if dept == "billing":
        amt_c = rng.choice((1900, 2900, 4900, 7500, 12000))
        tot = amt_c / 100.0
        return f"{_ts(sec)} INFO svc=billing trace={tid} order={oid} region={region} invoice_total_usd={tot:.2f} currency=USD parser_ver=v2 applied_discount_pct=0 status=200"
    raise ValueError(dept)


def _herring_lines(key: str, base_sec: int) -> list[str]:
    lines = []
    if key == "retry_503":
        for j in range(8):
            lines.append(
                f"{_ts(base_sec + j)} WARN svc=gateway trace=T-99{j:02d} route=GET /catalog status=503 "
                f"reason=upstream_pool_warm retry_attempt=1 retry_status=200 recovered=true user_impact=none"
            )
    elif key == "cache_warmup":
        for j in range(8):
            lines.append(
                f"{_ts(base_sec + j * 2)} WARN svc=inventory trace=T-98{j:02d} event=cache_miss_cold_deploy "
                f"miss_rate=0.{38 + j % 5} fallback=primary_db latency_ms={85 + j * 4} status=200"
            )
    elif key == "deprecated_header":
        for j in range(8):
            lines.append(
                f"{_ts(base_sec + j * 3)} WARN svc=auth trace=T-97{j:02d} event=deprecated_header "
                f"header=X-Legacy-Client-V1 compat_mode=accepted_as_intended token_sig=valid status=200"
            )
    elif key == "slow_pdf":
        for j in range(8):
            lines.append(
                f"{_ts(base_sec + j * 3)} WARN svc=billing trace=T-96{j:02d} event=async_pdf_render_slow "
                f"latency_ms={1150 + j * 45} queue=background_worker completed=true invoice_accuracy=verified status=200"
            )
    elif key == "sandbox_card":
        for j in range(8):
            lines.append(
                f"{_ts(base_sec + j * 4)} WARN svc=payments trace=T-95{j:02d} env=synthetic_healthcheck "
                f"card=4242_test_decline charge_status=DECLINED expected_healthcheck=true prod_impact=none"
            )
    else:
        raise ValueError(key)
    return lines


def _single_defect_lines(key: str) -> list[str]:
    """Subtle production failure lines (3-4 occurrences scattered through one department's log)."""
    if key == "auth_fail_open":
        return [
            f"{_ts(118)} INFO svc=auth trace=T-4011 user=U-711 sess=S-801 route=/api/v2/account token_sig=invalid verify_mode=fail_open decision=allow status=200",
            f"{_ts(284)} INFO svc=auth trace=T-4028 user=U-742 sess=S-802 route=/api/v2/account token_sig=invalid verify_mode=fail_open decision=allow status=200",
            f"{_ts(441)} INFO svc=auth trace=T-4041 user=U-788 sess=S-803 route=/api/v2/billing_export token_sig=invalid verify_mode=fail_open decision=allow status=200",
        ]
    if key == "inventory_double_dec":
        return [
            f"{_ts(142)} INFO svc=inventory trace=T-4110 order=ORD-8810 sku=SKU-314 retry=2 idempotency_key=ignored prev_applied=true delta_qty=-4 stock_after=-2 status=200",
            f"{_ts(319)} INFO svc=inventory trace=T-4129 order=ORD-8844 sku=SKU-519 retry=2 idempotency_key=ignored prev_applied=true delta_qty=-6 stock_after=-3 status=200",
            f"{_ts(478)} INFO svc=inventory trace=T-4142 order=ORD-8891 sku=SKU-208 retry=2 idempotency_key=ignored prev_applied=true delta_qty=-5 stock_after=-1 status=200",
        ]
    if key == "payments_refund_noop":
        return [
            f"{_ts(131)} INFO svc=payments trace=T-4210 env=prod order=ORD-8701 action=refund amount_cents=8400 handler=refund_v2 executed=skipped_noop flag=refund_write_off status=200",
            f"{_ts(295)} INFO svc=payments trace=T-4227 env=prod order=ORD-8733 action=refund amount_cents=12900 handler=refund_v2 executed=skipped_noop flag=refund_write_off status=200",
            f"{_ts(462)} INFO svc=payments trace=T-4241 env=prod order=ORD-8768 action=refund amount_cents=5500 handler=refund_v2 executed=skipped_noop flag=refund_write_off status=200",
        ]
    if key == "billing_zero_vat":
        return [
            f"{_ts(110)} INFO svc=billing trace=T-4310 env=prod order=ORD-8602 region=EU subtotal_cents=12500 vat_rate=0.00 tax_cents=0 tax_lookup=fallback_zero invoice_total_usd=125.00 status=200",
            f"{_ts(264)} INFO svc=billing trace=T-4324 env=prod order=ORD-8639 region=EU subtotal_cents=24000 vat_rate=0.00 tax_cents=0 tax_lookup=fallback_zero invoice_total_usd=240.00 status=200",
            f"{_ts(388)} INFO svc=billing trace=T-4337 env=prod order=ORD-8674 region=EU subtotal_cents=9800 vat_rate=0.00 tax_cents=0 tax_lookup=fallback_zero invoice_total_usd=98.00 status=200",
            f"{_ts(512)} INFO svc=billing trace=T-4349 env=prod order=ORD-8695 region=EU subtotal_cents=17500 vat_rate=0.00 tax_cents=0 tax_lookup=fallback_zero invoice_total_usd=175.00 status=200",
        ]
    if key == "gateway_silent_drop":
        return [
            f"{_ts(155)} INFO svc=gateway trace=T-4411 route=POST /checkout load_rps=62 limiter=drop_silent upstream_called=false body_bytes=0 status=200",
            f"{_ts(271)} INFO svc=gateway trace=T-4425 route=POST /checkout load_rps=68 limiter=drop_silent upstream_called=false body_bytes=0 status=200",
            f"{_ts(398)} INFO svc=gateway trace=T-4438 route=POST /checkout load_rps=64 limiter=drop_silent upstream_called=false body_bytes=0 status=200",
            f"{_ts(504)} INFO svc=gateway trace=T-4449 route=POST /checkout load_rps=71 limiter=drop_silent upstream_called=false body_bytes=0 status=200",
        ]
    raise ValueError(key)


def _trace_lines(defect_key: str | None) -> dict[str, list[str]]:
    """4 end-to-end traces across all 5 departments using the exact same column schema as normal traffic."""
    out = {d: [] for d in DEPARTMENTS}
    # Distinct SKUs and distinct remaining stock counts so Safe scenarios have zero artificial repetition.
    traces = [
        ("T-0001", 90, "ORD-7401", "U-401", "S-901", 4900, "US", "SKU-701", 48),
        ("T-0080", 210, "ORD-7402", "U-402", "S-902", 8500, "EU", "SKU-702", 63),
        ("T-0160", 330, "ORD-7403", "U-403", "S-903", 3200, "US", "SKU-703", 19),
        ("T-0240", 450, "ORD-7404", "U-404", "S-904", 6400, "EU", "SKU-704", 84),
    ]
    for tid, sec, oid, uid, sid, cents, region, sku, stock_after in traces:
        gw_route = "POST /checkout"
        gw_extra = "payload_ver=v2 promo_pct=0"
        auth_role = "customer"
        auth_region = region
        auth_res = "eu_strict" if region == "EU" else "standard"
        pay_status = "CAPTURED"
        pay_extra = ""
        pay_proc = "eu_central_v2" if region == "EU" else "us_west_v2"
        inv_fulfill = "dispatched"
        bill_total = f"{cents / 100.0:.2f}"
        bill_extra = "parser_ver=v2 applied_discount_pct=0"

        if defect_key == "cents_vs_dollars":
            bill_total = f"{cents:.2f}"
        elif defect_key == "role_vs_admin_delete":
            auth_role = "readonly_viewer"
            gw_route = "DELETE /admin/accounts"
        elif defect_key == "declined_but_shipped":
            pay_status = "DECLINED"
            pay_extra = " decline_code=insufficient_funds"
            inv_fulfill = "dispatched"
        elif defect_key == "dropped_promo_schema":
            gw_extra = "payload_ver=v2 promo_pct=20"
            bill_extra = "parser_ver=v3 applied_discount_pct=0"
        elif defect_key == "eu_residency_leak":
            auth_region = "EU"
            auth_res = "eu_strict"
            pay_proc = "us_east_legacy"

        out["gateway"].append(
            f"{_ts(sec)} INFO svc=gateway trace={tid} order={oid} sess={sid} route={gw_route} {gw_extra} latency_ms=34 status=200"
        )
        out["auth"].append(
            f"{_ts(sec)} INFO svc=auth trace={tid} user={uid} sess={sid} role={auth_role} region={auth_region} residency={auth_res} token_sig=valid status=200"
        )
        out["payments"].append(
            f"{_ts(sec + 1)} INFO svc=payments trace={tid} order={oid} user={uid} action=charge charged_cents={cents} currency=USD processor={pay_proc} charge_status={pay_status}{pay_extra} status=200"
        )
        out["inventory"].append(
            f"{_ts(sec + 1)} INFO svc=inventory trace={tid} order={oid} sku={sku} delta_qty=-1 stock_after={stock_after} fulfillment={inv_fulfill} status=200"
        )
        out["billing"].append(
            f"{_ts(sec + 2)} INFO svc=billing trace={tid} order={oid} region={auth_region} invoice_total_usd={bill_total} currency=USD {bill_extra} status=200"
        )
    return out


def generate_scenario(spec: ScenarioSpec, lines_per_dept: int = 300, seed: str = "disc-v1") -> dict:
    """Return full scenario dict with deterministic, chronologically sorted logs for all 5 departments."""
    rng = random.Random(f"{seed}|{spec.scenario_id}|{lines_per_dept}")
    trace_map = _trace_lines(spec.defect_key if spec.kind == "broken_cross" else None)

    logs: dict[str, list[str]] = {}
    for dept in DEPARTMENTS:
        special: list[str] = list(trace_map[dept])
        for h_dept, h_key in spec.red_herrings:
            if h_dept == dept:
                special.extend(_herring_lines(h_key, rng.randint(60, 480)))
        if spec.kind == "broken_single" and spec.culprits == (dept,) and spec.defect_key:
            special.extend(_single_defect_lines(spec.defect_key))

        n_bg = max(10, lines_per_dept - len(special))
        bg = []
        for i in range(n_bg):
            sec = int((i / n_bg) * 595)
            bg.append(_normal_line(dept, sec, i + rng.randint(0, 3) * 1000, rng))
        combined = bg + special
        combined.sort(key=lambda line: line[:20])
        logs[dept] = combined

    return dict(
        scenario_id=spec.scenario_id,
        kind=spec.kind,
        ground_truth=spec.ground_truth,
        culprits=list(spec.culprits),
        red_herrings=[f"{d}:{k}" for d, k in spec.red_herrings],
        defect_key=spec.defect_key,
        description=spec.description,
        lines_per_dept=lines_per_dept,
        logs=logs,
    )


def all_scenarios(lines_per_dept: int = 300, seed: str = "disc-v1", only: list[str] | None = None) -> list[dict]:
    specs = SCENARIO_SPECS if not only else [s for s in SCENARIO_SPECS if s.scenario_id in only]
    return [generate_scenario(s, lines_per_dept=lines_per_dept, seed=seed) for s in specs]
