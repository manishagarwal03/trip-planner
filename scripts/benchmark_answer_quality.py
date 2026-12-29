"""Real H4C conversations; persist diagnostics and review labels, not travel content."""
import argparse
from datetime import date, datetime
import json
import os
from pathlib import Path
import re
from time import perf_counter

SCENARIOS = Path(__file__).resolve().parents[1] / "experiments/quality/scenarios.json"
DIMENSIONS = {
    "correctness": "Are factual claims accurate or explicitly qualified?",
    "faithfulness": "Do cited evidence and live results support the claims?",
    "constraints": "Are mandatory requirements and trip facts respected?",
    "relevance": "Does the answer address the latest request?",
    "completeness": "Does it cover important requested information and limitations?",
    "user_experience": "Is it clear, practical and free of unnecessary follow-up questions?",
}
LABELS = {"p": "pass", "f": "fail", "u": "unverified", "n": "not_applicable", "": "pending"}
CASES = ("international", "domestic", "visa", "planning", "flight")


def select_cases(requested, live_maps, live_flight):
    cases = list(dict.fromkeys(requested or
                 (["international", "domestic", "visa"] + (["planning"] if live_maps else []))))
    if "planning" in cases and not live_maps:
        raise ValueError("Planning scenario requires --live-maps.")
    if ("flight" in cases or live_flight) and not (cases == ["flight"] and live_flight):
        raise ValueError("Flight testing must run separately: --case flight --live-flight.")
    return cases


def review_dimensions(turn, read=input):
    print("\nScenario-specific acceptance checks:")
    for check in turn["checks"]:
        print(" - " + check)
    print("Score each dimension: p=pass, f=fail, u=unverified, n=not applicable, Enter=pending.")
    scores = {}
    for key, question in DIMENSIONS.items():
        while True:
            value = read(f"{key}: {question} ").strip().lower()
            if value in LABELS:
                scores[key] = LABELS[value]
                break
            print("Please enter p, f, u, n or Enter.")
    return scores


def outcome_for(metrics, tool):
    """Use actual tool outcomes, not merely advertised tool availability."""
    statuses = []
    for metric in metrics:
        for event in metric.get("live_tool_events", []) + metric.get("web_tool_events", []):
            if event.get("tool") == tool:
                statuses.append(event.get("outcome"))
        status = metric.get("research_requirements", {}).get(tool)
        if status:
            statuses.append(status)
        if metric.get("stage") == "direct_" + tool:
            statuses.append(metric.get("status"))
    if "ok" in statuses:
        return "ok"
    return next((s for s in reversed(statuses) if s), "not_observed")


def turn_issues(turn, actions, routing, metrics):
    issues = []
    if actions != turn["actions"]:
        issues.append("unexpected_actions")
    if routing.get("direct_lookup"):
        issues.append("unexpected_direct_lookup")
    if routing.get("context_extraction_failed") and not routing.get("context_optional_fallback"):
        issues.append("context_extraction_failed")
    if routing.get("context_optional_fallback"):
        issues.append("context_optional_fallback")
    if any(m.get("failed") for m in metrics):
        issues.append("execution_failed")
    if any(m.get("research_contract_status") == "incomplete" for m in metrics):
        issues.append("research_contract_incomplete")
    for tool in turn["tools"]:
        if outcome_for(metrics, tool) != "ok":
            issues.append("required_tool_not_verified:" + tool)
    return issues


def summarize(rows, budget):
    metrics = [m for row in rows for m in row["metrics"]]
    counts = {label: 0 for label in LABELS.values()}
    reviewed_turns = 0
    for row in rows:
        scores = row["review"]
        for value in scores.values():
            counts[value] += 1
        if all(v != "pending" for v in scores.values()):
            reviewed_turns += 1
    return {
        "turns": len(rows),
        "turns_with_execution_issues": sum(bool(r["issues"]) for r in rows),
        "reviewed_turns": reviewed_turns,
        "manual_ratings": counts,
        "elapsed_execution_seconds": round(sum(r["elapsed_seconds"] for r in rows), 3),
        "reported_successful_llm_requests": sum(m.get("token_usage", {}).get("successful_requests", 0) for m in metrics),
        "reported_total_tokens": sum(m.get("token_usage", {}).get("total_tokens", 0) for m in metrics),
        "tool_attempts": {k: sum(m.get("tool_calls", {}).get(k, 0) for m in metrics)
                          for k in ("search", "extract", "maps")},
        "live_lookup_attempts": {k: budget.get("calls", {}).get(k, 0)
                                 for k in ("places", "route", "matrix", "flights")},
        "shared_lookup_budget": budget,
        "limitations": "No automated factual score. Unverified or pending reviews are not passes. Provider-reported usage may omit unsuccessful calls. Empty or failed lookups can be safe but incomplete."
    }


def checkpoint(path, header, rows, budget, completed):
    artifact = {**header, "completed": completed, "turns": rows, "summary": summarize(rows, budget)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_case(chat, case, turns, rows, save, safe_metric, safe_routing, *, review=False, read=input):
    for turn in turns:
        print(f"\n=== {case}/{turn['id']} ===\nUser: {turn['message']}", flush=True)
        start = perf_counter()
        row = {
            "case": case, "turn": turn["id"], "expected_actions": turn["actions"],
            "required_tools": turn["tools"], "checks": turn["checks"],
            "actions": [], "routing": {}, "metrics": [], "issues": [],
            "review": dict.fromkeys(DIMENSIONS, "pending"),
        }
        reply = None
        try:
            result = chat.ask(turn["message"])
            row["actions"] = [a.value for a in result.actions]
            row["routing"] = safe_routing(result.routing)
            row["metrics"] = [safe_metric(m) for m in result.metrics]
            row["issues"] = turn_issues(turn, row["actions"], row["routing"], row["metrics"])
            reply = result.reply
        except Exception as exc:
            row["issues"] = ["turn_exception:" + type(exc).__name__]
        row["elapsed_seconds"] = round(perf_counter() - start, 3)
        rows.append(row)
        save()  # durable diagnostics before manual review or a later failure
        if reply is not None:
            print("\nTrip Planner:\n" + reply, flush=True)
            if review:
                row["review"] = review_dimensions(turn, read)
                save()
        else:
            print("Turn failed; see diagnostic error type in artifact.")
        print(f"Execution: {row['elapsed_seconds']}s | {row['issues'] or 'no detected execution issues'}")
        # The reply is transient; no answer, source content or tool arguments in rows.


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="h4c")
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    p.add_argument("--model")
    p.add_argument("--router-provider", choices=["openai", "gemini"], default="openai")
    p.add_argument("--router-model")
    p.add_argument("--max-iter", type=int, default=8)
    p.add_argument("--live-maps", action="store_true")
    p.add_argument("--maps-limit", type=int, choices=range(1, 16), default=8)
    p.add_argument("--live-flight", action="store_true")
    p.add_argument("--confirm-no-model-training", action="store_true")
    p.add_argument("--confirm-paid-flight-subscription", action="store_true")
    p.add_argument("--departure-date", type=date.fromisoformat)
    p.add_argument("--return-date", type=date.fromisoformat)
    p.add_argument("--review", action="store_true", help="Manually score each displayed answer.")
    p.add_argument("--list-cases", action="store_true")
    args = p.parse_args(argv)
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    if args.list_cases:
        for case, turns in scenarios.items():
            print(case + ": " + ", ".join(t["id"] for t in turns))
        return 0
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,60}", args.label) or args.max_iter < 1:
        p.error("Invalid label or max-iter.")
    try:
        cases = select_cases(args.case, args.live_maps, args.live_flight)
    except ValueError as exc:
        p.error(str(exc))
    if args.live_flight:
        if (not args.departure_date or not args.return_date or args.departure_date <= date.today()
                or (args.return_date - args.departure_date).days != 4):
            p.error("Flight scenario requires future dates exactly four days apart (five calendar days).")
    elif args.departure_date or args.return_date:
        p.error("Dates are only used in the flight scenario.")
    if args.live_maps or args.live_flight:
        if not args.confirm_no_model_training:
            p.error("Live specialist tools require confirmed no-model-training settings.")
        if args.live_flight and not args.confirm_paid_flight_subscription:
            p.error("Flight scenario requires confirmed paid subscription.")
    if os.getenv("CREWAI_TRACING_ENABLED", "").strip().lower() in {"true", "1", "yes", "on"}:
        p.error("Disable tracing before live answer-quality benchmarking.")
    from trip_planner.config.settings import get_settings
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.services.direct_lookup import DirectLookupSession
    from trip_planner.services.live_research import LiveToolPolicy
    from scripts.benchmark_agent_tools import safe_metric
    from scripts.routing_diagnostics import safe_routing

    settings = get_settings()
    model = args.model or settings.get_model(args.provider)
    router_model = args.router_model or ("gpt-4.1" if args.router_provider == "openai"
                                             else settings.get_model(args.router_provider))
    policy = LiveToolPolicy(args.live_maps, args.live_flight,
                            args.confirm_no_model_training, args.confirm_paid_flight_subscription)
    runtime = ConversationRuntime(
        LLMOverrides(provider=args.provider, model=model, temperature=0.2, max_tokens=8192),
        router_overrides=LLMOverrides(provider=args.router_provider, model=router_model,
                                      temperature=0, max_tokens=4096),
        max_iter=args.max_iter)
    shared = DirectLookupSession(maps_limit=args.maps_limit if args.live_maps else 0,
                                 flight_limit=int(args.live_flight))
    path = Path("artifacts/quality") / f"answer-quality-{args.label}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"mode": "live_answer_quality", "label": args.label, "cases": cases,
              "provider": args.provider, "model": model, "router_provider": args.router_provider,
              "router_model": router_model, "max_iter": args.max_iter,
              "live_maps": args.live_maps, "live_flight": args.live_flight,
              "review_dimensions": DIMENSIONS,
              "content_policy": "Replies displayed locally only; no raw replies, sources, tool payloads or conversation state saved."}
    rows = []
    save = lambda: checkpoint(path, header, rows, shared.metrics(), False)
    save()
    print(f"Diagnostic artifact: {path}\nDo not redirect or record live answers. Review them locally.")
    try:
        for case in cases:
            # Real fresh state per scenario; shared paid-tool budget for whole run.
            chat = TripConversation(runtime, direct_lookups=shared, live_policy=policy)
            turns = scenarios[case]
            if case == "flight":
                turns = [{**t, "message": t["message"].format(
                    departure=args.departure_date.isoformat(), returning=args.return_date.isoformat())} for t in turns]
            run_case(chat, case, turns, rows, save, safe_metric, safe_routing, review=args.review)
        checkpoint(path, header, rows, shared.metrics(), True)
    except (KeyboardInterrupt, EOFError):
        save()
        print(f"Interrupted; partial diagnostics saved: {path}")
        return 130
    print(json.dumps(summarize(rows, shared.metrics()), indent=2))
    print(f"Artifact: {path}")
    return int(any(r["issues"] or "fail" in r["review"].values() for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())