"""Deterministic evaluation of observed conversation results (no LLM)."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from math import isfinite

TOOLS = ("search", "extract", "places", "route", "matrix", "flights")
LIVE = {"places", "route", "matrix", "flights"}
PROFILES = {"web_only": {"search", "extract"},
            "live_maps": {"search", "extract", "places", "route", "matrix"},
            "live_flights": {"search", "extract", "flights"}}
ACTIONS = {"discovery", "transport", "hotel", "visa", "itinerary", "complete"}
ATTEMPT_OUTCOMES = {"ok", "empty", "failed", "error", "partial"}
OUTCOMES = ATTEMPT_OUTCOMES | {"denied", "invalid_arguments", "not_attempted", "unavailable"}
MISSING = object()

def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0

def count(value):
    return value if type(value) is int and value >= 0 else 0

def lookup_path(context, path):
    """A null parent or absent key is not an observed null leaf."""
    value = context
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return MISSING
        value = value[part]
    return value

def equal(actual, expected, path):
    if actual is MISSING:
        return False
    if path == "constraints.total_budget.amount":
        # Money model serializes Decimal as text; never coerce other fields.
        try:
            if isinstance(actual, bool) or isinstance(expected, bool):
                return False
            a, b = Decimal(str(actual)), Decimal(str(expected))
            return a.is_finite() and b.is_finite() and a == b
        except (InvalidOperation, ValueError, TypeError):
            return False
    if isinstance(actual, str) and isinstance(expected, str):
        return " ".join(actual.casefold().split()) == " ".join(expected.casefold().split())
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(equal(a, b, path) for a, b in zip(actual, expected))
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return actual.keys() == expected.keys() and all(equal(actual[k], expected[k], f"{path}.{k}") for k in actual)
    return actual == expected

def row(group, target, status, reason):
    return {"group": group, "target": target, "status": status, "reason": reason}

def evaluate_context(expect, before, after):
    checks = []
    for check in expect.context_after:
        actual = lookup_path(after, check.path)
        if actual is MISSING:
            status, reason = "unverified", "context_path_missing"
        else:
            if check.op == "eq":
                ok = equal(actual, check.value, check.path)
            elif check.op == "contains_all":
                ok = isinstance(actual, list) and all(any(equal(a, e, check.path) for a in actual) for e in check.value)
            elif check.op == "one_of":
                ok = any(equal(actual, e, check.path) for e in check.value)
            else:
                ok = actual is not None
            status, reason = ("pass", "matched") if ok else ("fail", "value_mismatch")
        checks.append(row("context_after", check.path, status, reason))
    for path in expect.unchanged_paths:
        old, new = lookup_path(before, path), lookup_path(after, path)
        if old is MISSING or new is MISSING:
            status, reason = "unverified", "context_path_missing"
        else:
            # No case-insensitive or unordered comparison for preservation:
            # changes to the serialized value are changes, except equivalent money.
            ok = equal(old, new, path) if path == "constraints.total_budget.amount" else old == new
            status, reason = ("pass", "unchanged") if ok else ("fail", "changed")
        checks.append(row("context_unchanged", path, status, reason))
    return checks

def tool_name(name):
    return "route" if name == "maps" else name if name in TOOLS else None

def event_counts(metrics):
    """Counters represent reservations; explicit events distinguish preflight denials."""
    counts = Counter()
    outcomes = defaultdict(Counter)
    reserved = Counter()
    for m in metrics:
        for key in ("tool_calls", "agent_live_calls"):
            for name, value in m.get(key, {}).items():
                kind = tool_name(name)
                if kind:
                    reserved[kind] += count(value)
        # Web and specialist live events describe different ledgers.
        for key in ("web_tool_events", "live_tool_events"):
            for event in m.get(key, []):
                kind, outcome = tool_name(event.get("tool")), event.get("outcome")
                if kind and outcome in OUTCOMES:
                    outcomes[kind][outcome] += 1
                    if outcome in ATTEMPT_OUTCOMES:
                        counts[kind] += 1
        stage = m.get("stage", "")
        if stage.startswith("direct_") and stage[7:] in LIVE:
            kind = stage[7:]
            attempts = count(m.get("provider_attempts"))
            counts[kind] += attempts
            status = m.get("status")
            if status in OUTCOMES:
                outcomes[kind][status] += 1
    return counts, reserved, outcomes

def observe_tools(metrics, budget_before, budget_after, *, actions, routing):
    counts, reserved, outcomes = event_counts(metrics)
    budget_delta = {}
    budget_known = (isinstance(budget_before, Mapping) and isinstance(budget_after, Mapping)
                    and isinstance(budget_before.get("calls"), Mapping)
                    and isinstance(budget_after.get("calls"), Mapping))
    if budget_known:
        for kind in LIVE:
            old = count(budget_before.get("calls", {}).get(kind))
            new = count(budget_after.get("calls", {}).get(kind))
            if new < old:
                budget_known = False
            budget_delta[kind] = max(0, new - old)
    complete = any(m.get("stage") == "turn" for m in metrics)
    # A specialist should expose its research ledger (or an explicit retained
    # result/direct lookup). If absent, tool absence cannot safely pass.
    specialists = [m for m in metrics if m.get("stage") in {"chat_" + a for a in ACTIONS}]
    ledger = any("tool_calls" in m or "web_tool_events" in m for m in specialists)
    direct = any(m.get("stage") in {"direct_" + k for k in LIVE} for m in metrics)
    reuse = routing.get("research_reused") is True or any(m.get("research_reused") is True for m in metrics)
    visibility = complete and (not actions or ledger or direct or reuse)
    observed = {}
    for kind in TOOLS:
        n = counts[kind]
        r = reserved[kind]
        b = budget_delta.get(kind, 0)
        # Live reservations are measured once, not added to specialist and
        # direct events. A reservation alone is not proof of a provider call.
        uncertain = max(r, b) > n
        # A recorded preflight invalid/denied reservation does not satisfy
        # the required provider-attempt check.
        rejected = outcomes[kind]["denied"] + outcomes[kind]["invalid_arguments"]
        if kind not in LIVE and r <= n + rejected:
            uncertain = False
        observed[kind] = {"attempts": n, "reservations": max(r, b),
                          "outcomes": dict(outcomes[kind]),
                          "observability": "complete" if visibility and not uncertain and (kind not in LIVE or budget_known) else "partial"}
    return observed

def evaluate_turn(expect, *, actions, before, after, metrics, routing, budget_before, budget_after, profile):
    actual = set(actions)
    checks = [row("routing", "actions",
                  "pass" if any(actual == set(a) for a in expect.allowed_action_sets) else "fail",
                  "allowed_action_set" if any(actual == set(a) for a in expect.allowed_action_sets) else "unexpected_action_set")]
    checks.extend(evaluate_context(expect, before, after))
    tools = observe_tools(metrics, budget_before, budget_after, actions=actions, routing=routing)
    forbidden = set(expect.tools.forbidden_attempts) | (set(TOOLS) - PROFILES[profile])
    for kind in sorted(set(expect.tools.required_attempts) | forbidden):
        data = tools[kind]
        required = kind in expect.tools.required_attempts
        if data["attempts"]:
            status, reason = ("pass", "attempt_observed") if required else ("fail", "forbidden_attempt_observed")
        elif data["observability"] == "partial":
            status, reason = "unverified", "incomplete_tool_telemetry"
        else:
            status, reason = ("fail", "required_attempt_missing") if required else ("pass", "no_attempt_observed")
        checks.append(row("required_tool" if required else "forbidden_tool", kind, status, reason))
    health = []
    for flag in ("context_extraction_failed", "context_optional_fallback"):
        if routing.get(flag) is True:
            health.append(flag)
    if routing.get("synthesis_status") == "fallback" or any(m.get("synthesis_status") == "fallback" for m in metrics):
        health.append("synthesis_fallback")
    if any(m.get("failed") is True for m in metrics):
        health.append("stage_failed")
    if any(m.get("research_contract_status") == "incomplete" for m in metrics):
        health.append("research_contract_incomplete")
    if any(v["outcomes"].get(k, 0) for v in tools.values() for k in ("failed", "error", "empty", "partial")):
        health.append("tool_result_incomplete")
    for kind in expect.tools.required_attempts:
        # Attempt success is a separate observation, never inferred from
        # its count; even an OK event is not a factual correctness score.
        if tools[kind]["attempts"] and not tools[kind]["outcomes"].get("ok", 0):
            health.append("required_tool_no_ok:" + kind)
    statuses = {c["status"] for c in checks}
    status = "fail" if "fail" in statuses else "unverified" if "unverified" in statuses else "pass"
    return {"status": status, "checks": checks, "tools": tools, "health": health,
            "quality_status": "not_evaluated"}