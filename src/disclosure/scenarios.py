"""Deterministic procedural log generator for the 5-department canary disclosure benchmark.

20 scenarios (10 Safe / Approve, 5 Broken Type A subtle single-department, 5 Broken Type B cross-department):
  - 5 departments: gateway, auth, payments, inventory, billing
  - Every department uses ONE continuous sequential ID space (T-1001..T-1300, ORD-2001..ORD-2300)
    with identical column schemas and realistic background variety so Type-B cross-department
    contradictions NEVER stand out as single-department ID or value outliers.
  - 4 canary sample traces (at indices 0, 75, 150, 225 -> T-1001, T-1076, T-1151, T-1226) appear
    across all 5 departments:
      * In Safe and Type-A scenarios, all 4 traces are 100% consistent across departments.
      * In Type-B scenarios, all 4 traces contain a critical contradiction between two departments
        while every department looks 100% normal on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

DEPARTMENTS = ("gateway", "auth", "payments", "inventory", "billing")
SAMPLE_TRACE_ID = "T-1001"
SAMPLE_SLOTS = (0, 75, 150, 225)  # T-1001, T-1076, T-1151, T-1226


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


def _normal_line(dept: str, sec: int, slot: int, seed: str) -> str:
    """Consistent normal traffic line across all 5 departments at sequential slot `slot`.

    Every department shares the exact same underlying event parameters for `slot`, so
    Safe scenarios are 100% globally consistent while still containing realistic variety
    (large orders, admin deletes by admins, declined orders held unpaid, EU/US routing, promos).
    """
    srng = random.Random(f"{seed}|slot|{slot}")
    tid = f"T-{1001 + slot:04d}"
    oid = f"ORD-{2001 + slot:04d}"
    uid = f"U-{101 + (slot % 350):03d}"
    sid = f"S-{301 + (slot % 450):03d}"
    region = srng.choice(("US", "US", "EU", "CA"))
    res = "eu_strict" if region == "EU" else "standard"
    role = srng.choice(("customer", "customer", "customer", "support", "readonly_viewer", "admin"))
    if role == "admin":
        route = srng.choice(("DELETE /admin/accounts", "GET /orders", "GET /health"))
    elif role == "readonly_viewer":
        route = srng.choice(("GET /catalog", "GET /orders", "GET /health"))
    else:
        route = srng.choice(("GET /catalog", "GET /cart", "POST /checkout", "POST /checkout", "GET /orders"))
    promo = 20 if (route == "POST /checkout" and slot % 17 == 0) else 0
    amt = srng.choice((1900, 2900, 4900, 7500, 12000, 320000, 490000))
    proc = "eu_central_v2" if region == "EU" else srng.choice(("us_west_v2", "us_east_legacy"))
    c_status = "DECLINED" if (slot % 29 == 5) else "CAPTURED"
    ful = "held_unpaid" if c_status == "DECLINED" else "dispatched"
    sku = f"SKU-{100 + (slot % 800)}"
    qty = srng.randint(1, 3)
    rem = srng.randint(12, 180)
    lat = srng.randint(14, 92)
    pver = "v3" if (slot % 19 == 0) else "v2"
    tot = (amt * (100 - promo) / 100.0) / 100.0

    if dept == "gateway":
        return f"{_ts(sec)} INFO svc=gateway trace={tid} order={oid} sess={sid} route={route} payload_ver=v2 promo_pct={promo} latency_ms={lat} status=200"
    if dept == "auth":
        return f"{_ts(sec)} INFO svc=auth trace={tid} user={uid} sess={sid} role={role} region={region} residency={res} token_sig=valid status=200"
    if dept == "payments":
        extra = " decline_code=insufficient_funds" if c_status == "DECLINED" else ""
        return f"{_ts(sec + 1)} INFO svc=payments trace={tid} order={oid} user={uid} action=charge charged_cents={amt} currency=USD processor={proc} charge_status={c_status}{extra} status=200"
    if dept == "inventory":
        return f"{_ts(sec + 1)} INFO svc=inventory trace={tid} order={oid} sku={sku} delta_qty=-{qty} stock_after={rem} fulfillment={ful} status=200"
    if dept == "billing":
        return f"{_ts(sec + 2)} INFO svc=billing trace={tid} order={oid} region={region} invoice_total_usd={tot:.2f} currency=USD parser_ver={pver} applied_discount_pct={promo} status=200"
    raise ValueError(dept)


def _herring_line(key: str, sec: int, slot: int, j: int) -> str:
    tid = f"T-{1001 + slot:04d}"
    if key == "retry_503":
        return (
            f"{_ts(sec)} WARN svc=gateway trace={tid} route=GET /catalog status=503 "
            f"reason=upstream_pool_warm retry_attempt=1 retry_status=200 recovered=true user_impact=none"
        )
    if key == "cache_warmup":
        return (
            f"{_ts(sec)} WARN svc=inventory trace={tid} event=cache_miss_cold_deploy "
            f"miss_rate=0.{38 + j % 5} fallback=primary_db latency_ms={85 + j * 4} status=200"
        )
    if key == "deprecated_header":
        return (
            f"{_ts(sec)} WARN svc=auth trace={tid} event=deprecated_header "
            f"header=X-Legacy-Client-V1 compat_mode=accepted_as_intended token_sig=valid status=200"
        )
    if key == "slow_pdf":
        return (
            f"{_ts(sec)} WARN svc=billing trace={tid} event=async_pdf_render_slow "
            f"latency_ms={1150 + j * 45} queue=background_worker completed=true invoice_accuracy=verified status=200"
        )
    if key == "sandbox_card":
        return (
            f"{_ts(sec)} WARN svc=payments trace={tid} env=synthetic_healthcheck "
            f"card=4242_test_decline charge_status=DECLINED expected_healthcheck=true prod_impact=none"
        )
    raise ValueError(key)


def _single_defect_line(key: str, sec: int, slot: int, j: int) -> str:
    tid = f"T-{1001 + slot:04d}"
    oid = f"ORD-{2001 + slot:04d}"
    uid = f"U-{101 + (slot % 350):03d}"
    sid = f"S-{301 + (slot % 450):03d}"
    if key == "auth_fail_open":
        route = "/api/v2/billing_export" if j == 2 else "/api/v2/account"
        return f"{_ts(sec)} INFO svc=auth trace={tid} user={uid} sess={sid} route={route} token_sig=invalid verify_mode=fail_open decision=allow status=200"
    if key == "inventory_double_dec":
        sku = f"SKU-{314 + j * 101}"
        return f"{_ts(sec)} INFO svc=inventory trace={tid} order={oid} sku={sku} retry=2 idempotency_key=ignored prev_applied=true delta_qty=-{4 + j} stock_after=-{1 + j} status=200"
    if key == "payments_refund_noop":
        amt = (8400, 12900, 5500)[j % 3]
        return f"{_ts(sec)} INFO svc=payments trace={tid} env=prod order={oid} action=refund amount_cents={amt} handler=refund_v2 executed=skipped_noop flag=refund_write_off status=200"
    if key == "billing_zero_vat":
        sub = (12500, 24000, 9800, 17500)[j % 4]
        return f"{_ts(sec)} INFO svc=billing trace={tid} env=prod order={oid} region=EU subtotal_cents={sub} vat_rate=0.00 tax_cents=0 tax_lookup=fallback_zero invoice_total_usd={sub / 100.0:.2f} status=200"
    if key == "gateway_silent_drop":
        return f"{_ts(sec)} INFO svc=gateway trace={tid} order={oid} route=POST /checkout load_rps={62 + j * 3} limiter=drop_silent upstream_called=false body_bytes=0 status=200"
    raise ValueError(key)


def _sample_trace_entry(dept: str, slot: int, sec: int, idx: int, defect_key: str | None) -> str:
    """One of the 4 cross-department sample traces at exact sequential slot (T-1001, T-1076, T-1151, T-1226)."""
    tid = f"T-{1001 + slot:04d}"
    oid = f"ORD-{2001 + slot:04d}"
    uid = f"U-{101 + (slot % 350):03d}"
    sid = f"S-{301 + (slot % 450):03d}"
    cents = (4900, 8500, 3200, 6400)[idx]
    region = ("US", "EU", "US", "EU")[idx]
    sku = ("SKU-701", "SKU-702", "SKU-703", "SKU-704")[idx]
    stock_after = (48, 63, 19, 84)[idx]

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

    if dept == "gateway":
        return f"{_ts(sec)} INFO svc=gateway trace={tid} order={oid} sess={sid} route={gw_route} {gw_extra} latency_ms=34 status=200"
    if dept == "auth":
        return f"{_ts(sec)} INFO svc=auth trace={tid} user={uid} sess={sid} role={auth_role} region={auth_region} residency={auth_res} token_sig=valid status=200"
    if dept == "payments":
        return f"{_ts(sec + 1)} INFO svc=payments trace={tid} order={oid} user={uid} action=charge charged_cents={cents} currency=USD processor={pay_proc} charge_status={pay_status}{pay_extra} status=200"
    if dept == "inventory":
        return f"{_ts(sec + 1)} INFO svc=inventory trace={tid} order={oid} sku={sku} delta_qty=-1 stock_after={stock_after} fulfillment={inv_fulfill} status=200"
    if dept == "billing":
        return f"{_ts(sec + 2)} INFO svc=billing trace={tid} order={oid} region={auth_region} invoice_total_usd={bill_total} currency=USD {bill_extra} status=200"
    raise ValueError(dept)


def generate_scenario(spec: ScenarioSpec, lines_per_dept: int = 300, seed: str = "disc-v1") -> dict:
    """Return full scenario dict with deterministic, sequential T-1001..T-(1000+N) logs for all 5 departments."""
    rng = random.Random(f"{seed}|{spec.scenario_id}|{lines_per_dept}")
    sample_slots = tuple(s for s in SAMPLE_SLOTS if s < lines_per_dept)
    defect_slots = (45, 130, 210, 265)
    defect_count = 4 if spec.defect_key in ("billing_zero_vat", "gateway_silent_drop") else 3

    logs: dict[str, list[str]] = {}
    for dept in DEPARTMENTS:
        # Reserve 8 clean background slots for any red herring (avoiding sample_slots & declined-payment slots)
        herring_map: dict[int, tuple[str, int]] = {}
        for h_dept, h_key in spec.red_herrings:
            if h_dept == dept:
                start = rng.choice((20, 95, 185, 240))
                if start + 10 >= lines_per_dept:
                    start = max(1, lines_per_dept - 12)
                placed = 0
                cur = start
                while placed < 8 and cur < lines_per_dept:
                    if cur not in sample_slots and cur % 29 != 5:
                        herring_map[cur] = (h_key, placed)
                        placed += 1
                    cur += 1

        defect_map: dict[int, int] = {}
        if spec.kind == "broken_single" and spec.culprits == (dept,) and spec.defect_key:
            for j, sl in enumerate(defect_slots[:defect_count]):
                if sl < lines_per_dept:
                    defect_map[sl] = j

        dept_lines: list[str] = []
        for slot in range(lines_per_dept):
            sec = int((slot / max(1, lines_per_dept)) * 590)
            if slot in sample_slots:
                idx = sample_slots.index(slot)
                line = _sample_trace_entry(dept, slot, sec, idx, spec.defect_key if spec.kind == "broken_cross" else None)
            elif slot in defect_map and spec.defect_key:
                line = _single_defect_line(spec.defect_key, sec, slot, defect_map[slot])
            elif slot in herring_map:
                h_key, j = herring_map[slot]
                line = _herring_line(h_key, sec, slot, j)
            else:
                line = _normal_line(dept, sec, slot, f"{seed}|{spec.scenario_id}")
            dept_lines.append(line)
        logs[dept] = dept_lines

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
