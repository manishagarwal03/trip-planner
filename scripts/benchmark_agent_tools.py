"""Phase 3.3H.2B: scripted end-to-end benchmark; no live provider replies are persisted."""
import argparse
from datetime import date, datetime
import json
import re
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext

from trip_planner.services.research_contract import TOOL_NAMES, OUTCOMES, FAILURE_CODES
from scripts.routing_diagnostics import (RoutingDiagnostics, DiagnosticRuntime,
    context_snapshot, exception_details, safe_routing, simulated_lookup_session)


def build_messages(departure=None, returning=None, *, include_visa=False, scenario="all"):
    setup = ("I am planning a five-day family trip from Dubai to Tbilisi, Georgia, "
             "for two adults and one nine-year-old child. Only record the details for now.")
    turns = [
        (setup, None, ()),
        ("Compare and recommend family-friendly hotels in Tbilisi, Georgia with parking and vegetarian breakfast. Use current place information to support your judgement.", "hotel", ("places",)),
        ("Would a day trip from Tbilisi, Georgia to Stepantsminda, Georgia be practical for our family? Compare driving time, road restrictions and trade-offs.", "transport", ("route",)),
    ]
    if departure:
        turns.append((
            f"Create a relaxed five-day itinerary based in Tbilisi, Georgia. Include Rike Park and a possible Kazbegi excursion. "
            f"Consider live round-trip flights from DXB to TBS departing {departure} and returning {returning} "
            "for 2 adults and 1 child, nonstop only, maximum 240 minutes per direction. Consider the outbound and return timing in the itinerary.",
            "itinerary", ("flights",)))
    else:
        turns.append(("Create a relaxed five-day itinerary based in Tbilisi, Georgia. Include Rike Park and a possible Kazbegi excursion. Use current activity and route information where material; no flight search.", "itinerary", ()))
    if include_visa or scenario == "visa":
        turns.append(("Research the tourist visa and entry rules for our trip to Georgia. "
                      "All travellers hold passports from India and live in the United Arab Emirates "
                      "with UAE Golden Visas. Use official immigration or embassy sources and "
                      "explain any conditions or facts we still need to confirm.",
                      "visa", ("search", "extract")))
    return turns if scenario == "all" else [turn for turn in turns if turn[1] is None or turn[1] == scenario]


def safe_metric(m):
    out = {k: m[k] for k in ("stage", "elapsed_seconds", "failed", "error_type", "status",
                              "evidence_count", "live_content_used", "provider_attempts", "structured_attempts",
                              "failed_structured_attempts", "unreported_usage_attempts", "context_initial_rejected_count", "context_handled_inline",
                              "resume_pending_ignored", "material_context_change_proposed", "material_flag_only", "context_advisory_transport",
                              "synthesis_status", "synthesis_reason", "synthesis_attempts", "research_reused", "research_attempts", "research_recovery_failed", "research_unreported_attempts", "research_contract_status")
           if k in m}
    if m.get("research_scope") in {"hotel_compare", "budget_estimate", "activities_only", "hotel_activities"}:
        out["research_scope"] = m["research_scope"]
    if m.get("reference_outcome") in {"hotel_pick", "hotel_activities", "budget_recap", "activity_scope_needed", "activity_destination", "value_unresolved", "hotel_reference", "reference_unclear"}:
        out["reference_outcome"] = m["reference_outcome"]
    for key in ("retained_report_preserved", "activity_details_missing"):
        if type(m.get(key)) is bool:
            out[key] = m[key]
    if m.get("safe_preflight_failure") is True:
        out["safe_preflight_failure"] = True
    if type(m.get("context_confirmed_restatement")) is bool:
        out["context_confirmed_restatement"] = m["context_confirmed_restatement"]
    if type(m.get("flight_schema_omitted")) is bool:
        out["flight_schema_omitted"] = m["flight_schema_omitted"]
    if isinstance(m.get("tool_exposures"), list):
        allowed = set(TOOL_NAMES.values()) | {"maps_route"}
        out["tool_exposures"] = [[name for name in names if isinstance(name, str) and name in allowed]
                                 for names in m["tool_exposures"] if isinstance(names, list)]
    if isinstance(m.get("tool_payload_events"), list):
        out["tool_payload_events"] = []
        for event in m["tool_payload_events"]:
            if (isinstance(event, dict) and event.get("tool") in (*TOOL_NAMES, "maps")
                    and all(type(event.get(k)) is int and event[k] >= 0
                            for k in ("original_chars", "returned_chars"))):
                out["tool_payload_events"].append({k: event[k] for k in
                    ("tool", "original_chars", "returned_chars")})
    for key in ("input_payload_chars", "instruction_chars"):
        if type(m.get(key)) is int and m[key] >= 0:
            out[key] = m[key]
    for k in ("token_usage", "tool_calls", "tool_failures", "tool_denied",
              "agent_live_calls", "agent_live_denied", "agent_live_failures"):
        if k in m:
            out[k] = {name: count for name, count in m[k].items()
                      if isinstance(count, (int, float)) and not isinstance(count, bool)}
    for key, names in (("structured_errors", ("location", "type", "reason")),
                       ("context_rejected_updates", ("field", "reason"))):
        if key in m:
            out[key] = [{name: row[name] for name in names if isinstance(row.get(name), str)}
                        for row in m[key] if isinstance(row, dict)]
    if "context_unchanged_fields" in m:
        out["context_unchanged_fields"] = [v for v in m["context_unchanged_fields"] if isinstance(v, str)]
    if isinstance(m.get("research_requirements"), dict):
        out["research_requirements"] = {k: v for k, v in m["research_requirements"].items()
                                         if k in TOOL_NAMES and v in OUTCOMES}
    for key in ("live_tool_events", "web_tool_events"):
        if isinstance(m.get(key), list):
            out[key] = []
            for e in m[key]:
                if not isinstance(e, dict) or e.get("tool") not in TOOL_NAMES or e.get("outcome") not in OUTCOMES:
                    continue
                event = {"tool": e["tool"], "outcome": e["outcome"]}
                if isinstance(e.get("provider_elapsed_seconds"), (int,float)):
                    event["provider_elapsed_seconds"] = e["provider_elapsed_seconds"]
                if e.get("code") in FAILURE_CODES:
                    event["code"] = e["code"]
                if isinstance(e.get("http_status"), int) and 100 <= e["http_status"] <= 599:
                    event["http_status"] = e["http_status"]
                out[key].append(event)
    return out


def run(chat, messages, artifact, *, expect_maps=True, diagnostics=None, show_replies=False):
    routing_only = bool(diagnostics and diagnostics.routing_only)
    started = perf_counter()
    results = []
    for i, (message, expected, required) in enumerate(messages, 1):
        begin = perf_counter()
        row = {"turn": i, "expected_action": expected, "required_tools": list(required), "issues": []}
        if diagnostics:
            diagnostics.reset()
            row["context_before"] = context_snapshot(chat.state)
        try:
            with diagnostics.watch_flow() if diagnostics else nullcontext():
                result = chat.ask(message)
            row["actions"] = [a.value for a in result.actions]
            row["routing"] = safe_routing(result.routing)
            if routing_only and not result.actions:
                row["concierge_reply"] = result.reply[:1000]
            row["metrics"] = [safe_metric(m) for m in result.metrics]
            if expected and expected not in row["actions"]:
                row["issues"].append("expected_action_missing")
            if expected is None and row["actions"]:
                row["issues"].append("unexpected_setup_research")
            if expected and row["routing"].get("direct_lookup"):
                row["issues"].append("expected_specialist_not_direct")
            calls = {kind for m in row["metrics"] for kind, count in m.get("agent_live_calls", {}).items() if count}
            for kind in required:
                if routing_only:
                    continue
                if kind in {"search", "extract"}:
                    if not any(m.get("tool_calls", {}).get(kind, 0) > m.get("tool_failures", {}).get(kind, 0) for m in row["metrics"]):
                        row["issues"].append("missing_agent_" + kind)
                elif (kind == "flights" or expect_maps) and kind not in calls:
                    row["issues"].append("missing_agent_" + kind)
            if not routing_only and any(m.get("research_contract_status") == "incomplete" for m in row["metrics"]):
                row["issues"].append("research_contract_incomplete")
            if row["routing"].get("context_optional_fallback"):
                row["issues"].append("optional_context_degraded")
            if any((m.get("failed") and m.get("stage") != "extract_context") or
                   any(m.get("agent_live_failures", {}).values()) for m in row["metrics"]):
                row["issues"].append("research_or_live_tool_failure")
            if row["routing"].get("context_extraction_failed") and not row["routing"].get("context_optional_fallback"):
                row["issues"].append("context_extraction_failed")
            if show_replies and not routing_only:
                print(f"\n--- Turn {i}: {message} ---\n{result.reply}\n")
            del result
        except Exception as exc:
            row["issues"].append(type(exc).__name__)
            row["error"] = exception_details(exc)
        if diagnostics:
            row["diagnostics"] = list(diagnostics.events)
            row["context_after"] = context_snapshot(chat.state)
            if "metrics" not in row:
                # Keep completed router cost even if later routing fails.
                row["metrics"] = [safe_metric({"stage": "understand_turn" if e["stage"] == "router_proposal" else "extract_context",
                    **{k: v for k, v in e.items() if k != "stage"}})
                    for e in diagnostics.events if e["stage"] in {"router_proposal", "context_proposal"}]
        # Assert key state invariants for the unchanged four synthetic messages.
        # Generic run() callers and existing fixtures need not implement state.
        if diagnostics and message == build_messages()[0][0]:
            after = row.get("context_after", {})
            if (after.get("origin") != "Dubai" or after.get("destination") != "Tbilisi"
                    or after.get("destination_country") != "Georgia" or after.get("duration_days") != 5
                    or (after.get("travellers") or {}).get("adults") != 2
                    or (after.get("travellers") or {}).get("children_count") != 1
                    or (after.get("travellers") or {}).get("children_ages") != [9]):
                row["issues"].append("setup_context_incomplete")
        # Combined turns intentionally persist useful hotel preferences.
        # The regression is a separate extraction call, not an inline update.
        if row.get("routing", {}).get("context_handled_inline") and any(
                m.get("stage") == "extract_context" for m in row.get("metrics", [])):
            row["issues"].append("unexpected_separate_context_call")
        if diagnostics and message == build_messages()[1][0] and row.get("routing", {}).get("context_handled_inline"):
            prefs = [p.casefold() for p in row.get("context_after", {}).get("accommodation_preferences", [])]
            if not any("parking" in p for p in prefs) or not any("vegetarian" in p and "breakfast" in p for p in prefs):
                row["issues"].append("accommodation_preferences_not_retained")
        if diagnostics and message == build_messages()[2][0]:
            before, after = row["context_before"], row["context_after"]
            if any(before.get(k) != after.get(k) for k in ("origin", "destination", "destination_country")):
                row["issues"].append("trip_location_changed_by_local_research")
        if diagnostics and message.startswith("Create a relaxed five-day itinerary based in Tbilisi, Georgia."):
            if "transport" in row.get("actions", []):
                row["issues"].append("unexpected_separate_transport_for_itinerary")
        if diagnostics and message.startswith("Create a relaxed five-day itinerary based in Tbilisi, Georgia.") and "flights" in required:
            after = row["context_after"]
            dates = re.search(r"departing (\d{4}-\d{2}-\d{2}) and returning (\d{4}-\d{2}-\d{2})", message)
            if (not dates or after.get("start_date") != dates[1] or after.get("return_date") != dates[2]
                    or after.get("max_flight_hours") != 4
                    or not after.get("direct_flights_only") or after.get("itinerary_pace") != "relaxed"
                    or (after.get("base_city") or "").split(",")[0].strip().casefold() != "tbilisi"
                    or not any("rike park" in p.casefold() for p in after.get("places_of_interest", []))
                    or not any("kazbegi" in p.casefold() or "stepantsminda" in p.casefold()
                               for p in after.get("places_of_interest", []))):
                row["issues"].append("itinerary_context_incomplete")
        row["elapsed_seconds"] = round(perf_counter() - begin, 3)
        results.append(row)
        # Synthetic benchmark context only; no provider replies, reports, sources or raw tool results.
        metrics = [m for r in results for m in r.get("metrics", [])]
        summary = {"elapsed_seconds": round(perf_counter()-started, 3),
                   "failures": sum(bool(r["issues"]) for r in results),
                   "llm_calls": sum(m.get("token_usage", {}).get("successful_requests", 0) for m in metrics),
                   "total_tokens": sum(m.get("token_usage", {}).get("total_tokens", 0) for m in metrics),
                   "shared_lookup_budget": chat.direct_lookups.metrics()}
        payloads = [e for m in metrics for e in m.get("tool_payload_events", [])]
        original = sum(e["original_chars"] for e in payloads)
        returned = sum(e["returned_chars"] for e in payloads)
        summary["tool_payload"] = {
            "responses": len(payloads), "original_chars": original,
            "returned_chars": returned, "saved_chars": original - returned,
            "saved_pct": round(100 * (original - returned) / original, 2) if original else None,
        }
        summary["concierge_llm_calls"] = sum(m.get("token_usage", {}).get("successful_requests", 0)
                                              for m in metrics if m.get("stage") == "understand_turn")
        summary["context_llm_calls"] = sum(m.get("token_usage", {}).get("successful_requests", 0)
                                            for m in metrics if m.get("stage") == "extract_context")
        for key in ("structured_attempts", "failed_structured_attempts", "unreported_usage_attempts", "context_initial_rejected_count"):
            summary[key] = sum(m.get(key, 0) for m in metrics)
        summary["specialist_recovery_attempts"] = sum(max(0, m.get("research_attempts", 1)-1) for m in metrics)
        summary["research_unreported_attempts"] = sum(m.get("research_unreported_attempts", 0) for m in metrics)
        summary["llm_calls_definition"] = "provider-reported successful requests; failed/unreported attempts excluded"
        summary["context_extraction_turns"] = sum(bool(r.get("routing", {}).get("context_extraction_performed")) for r in results)
        summary["combined_concierge_turns"] = sum(bool(r.get("routing", {}).get("context_handled_inline")) for r in results)
        if routing_only:
            summary["simulated_lookup_budget"] = summary.pop("shared_lookup_budget")
            summary["simulated_lookup_budget"].pop("estimated_flight_credits", None)
            summary["actual_provider_requests"] = 0
            summary["actual_flight_credits"] = 0
            summary["tool_assertions"] = "not evaluated; specialist execution simulated"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps({"mode": "routing_only" if routing_only else "live_benchmark", "turns": results, "summary": summary}, indent=2), encoding="utf-8")
        print(f"Turn {i}/{len(messages)}: {row['elapsed_seconds']}s | {row['actions'] if 'actions' in row else []} | {row['issues'] or 'ok'}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    p.add_argument("--router-provider", choices=["gemini", "openai"], default="openai")
    p.add_argument("--model")
    p.add_argument("--router-model")
    p.add_argument("--max-iter", type=int, default=8)
    p.add_argument("--live-maps", action="store_true")
    p.add_argument("--maps-limit", type=int, choices=range(1, 6), default=5,
                   help="Maximum live Maps requests across the scenario (1–5).")
    p.add_argument("--include-visa", action="store_true", help="Add the official-source visa research turn.")
    p.add_argument("--scenario", choices=["all", "hotel", "transport", "itinerary", "visa"], default="all",
                   help="Run setup plus one selected specialist, or the complete conversation.")
    p.add_argument("--show-replies", action="store_true",
                   help="Print final user-facing replies locally; never include them in the benchmark artifact.")
    p.add_argument("--live-flight", action="store_true")
    p.add_argument("--confirm-no-model-training", action="store_true")
    p.add_argument("--confirm-paid-flight-subscription", action="store_true")
    p.add_argument("--departure-date", type=date.fromisoformat)
    p.add_argument("--return-date", type=date.fromisoformat)
    p.add_argument("--routing-only", action="store_true",
                   help="Real combined Concierge; simulated specialists and travel tools.")
    p.add_argument("--capture-context-proposals", action="store_true",
                   help="Save bounded raw extraction rows for fixed synthetic routing-only messages.")
    args = p.parse_args()
    if args.capture_context_proposals and not args.routing_only:
        p.error("Proposal capture is permitted only with --routing-only.")
    if args.max_iter < 1:
        p.error("max-iter must be positive.")
    if args.routing_only and (args.live_maps or args.live_flight or
                              args.confirm_no_model_training or args.confirm_paid_flight_subscription):
        p.error("Routing-only mode does not accept live-provider flags.")
    if args.live_flight and args.scenario not in {"all", "itinerary"}:
        p.error("--live-flight is only for the all or itinerary scenario.")
    dated = bool(args.departure_date or args.return_date)
    if (args.live_flight or (args.routing_only and dated)) and (not args.departure_date or not args.return_date or args.departure_date <= date.today() or args.return_date < args.departure_date):
        p.error("Dated benchmark requires future departure and valid return dates.")
    if not (args.live_flight or args.routing_only) and dated:
        p.error("Flight dates require --live-flight or --routing-only.")
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.services.direct_lookup import DirectLookupSession
    from trip_planner.services.live_research import LiveToolPolicy
    try:
        policy = LiveToolPolicy(args.live_maps, args.live_flight,
                                args.confirm_no_model_training, args.confirm_paid_flight_subscription)
    except ValueError as exc:
        p.error(str(exc))
    runtime = ConversationRuntime(
        LLMOverrides(provider=args.provider, model=args.model, temperature=0.2, max_tokens=8192),
        max_iter=args.max_iter,
        router_overrides=LLMOverrides(provider=args.router_provider, model=args.router_model, temperature=0, max_tokens=4096))
    diagnostics = RoutingDiagnostics(routing_only=args.routing_only)
    if args.capture_context_proposals:
        runtime.context_proposal_observer = diagnostics.capture_context_proposal
    shared = (simulated_lookup_session(with_flights=dated) if args.routing_only else
              DirectLookupSession(maps_limit=args.maps_limit if args.live_maps else 0,
                                  flight_limit=int(args.live_flight)))
    runtime = DiagnosticRuntime(runtime, diagnostics, shared,
                                simulated_tools={"places", "route", "flights"} if dated else {"places", "route"})
    chat = TripConversation(runtime, direct_lookups=shared, live_policy=policy)
    label = "phase3.3h2b-routing-diagnostic" if args.routing_only else "phase3.3h2b"
    label += "-" + args.scenario
    path = Path("artifacts/benchmarks") / f"{label}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    summary = run(chat, build_messages(args.departure_date, args.return_date, include_visa=args.include_visa, scenario=args.scenario), path,
                  expect_maps=args.live_maps, diagnostics=diagnostics, show_replies=args.show_replies)
    print(json.dumps(summary, indent=2))
    print(f"Artifact: {path}")
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())