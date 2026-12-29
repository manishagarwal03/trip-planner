"""Fixed synthetic natural-language regression. Real Concierge, no travel providers.

Compatible with H.1 final and H.2B. Never add real user messages or credentials to
this script: it captures synthetic model-proposed context values and quotes.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter

from trip_planner.models.conversation import ConversationProposal, ConversationState, TripContext, Message
from trip_planner.models.discovery import DiscoveryOption
from trip_planner.services.candidate_validation import normalize_country
from scripts.routing_diagnostics import RoutingDiagnostics, DiagnosticRuntime, simulated_lookup_session, safe_routing, exception_details
from scripts.benchmark_agent_tools import safe_metric, build_messages

INTERNATIONAL = (
    "I want a five-day family vacation from Dubai for two adults and a nine-year-old child. "
    "Suggest three international destinations with nonstop flights of no more than four hours in either direction. "
    "Exclude UAE, Oman, Saudi Arabia, Bahrain, Qatar and Kuwait. "
    "We prefer mountains, nature, adventure and vegetarian food."
)
DOMESTIC = (
    "We are a family of three, planning a four-day domestic vacation from Bengaluru in India. "
    "We prefer travelling by car rather than flying. Recommend three destinations within approximately five hours "
    "of driving. We enjoy nature, wildlife and relaxing holidays."
)
VISA = "I live in Dubai and want to visit Georgia for five days. Do I need a visa?"
VISA_ANSWER = (
    "All three travellers hold Indian passports and valid UAE Golden Visas. We are travelling for tourism. "
    "Please research the official entry requirements, including residence permit validity, permitted stay "
    "and any additional documents."
)
FOLLOWUP = "Which of these would be best for our family and why?"
FIXTURE = (("Cairo", "Egypt"), ("Mumbai", "India"), ("Aosta Valley", "Italy"))
EXCLUDED = {"United Arab Emirates", "Oman", "Saudi Arabia", "Bahrain", "Qatar", "Kuwait"}

CASES = {
    "international": [("international", INTERNATIONAL)],
    "domestic": [("domestic", DOMESTIC)],
    "visa": [("visa_missing", VISA), ("visa_answer", VISA_ANSWER)],
    "hotel": [("hotel_setup", build_messages()[0][0]), ("hotel_preferences", build_messages()[1][0])],
    "followup": [("followup", FOLLOWUP)],
}


def seed_followup():
    # Taken from the observed shortlist solely to test reference resolution.
    # No flight or destination feasibility facts are asserted by these fixtures.
    return ConversationState(
        context=TripContext(origin="Dubai", duration_days=5,
            travellers={"adults": 2, "children_count": 1, "children_ages": [9]},
            constraints={"max_flight_hours": 4, "direct_flights_only": True,
                         "excluded_countries": sorted(EXCLUDED)}),
        discoveries=[DiscoveryOption(city_or_region=city, country=country,
                    suitability_rationale="Synthetic shortlist fixture; no feasibility asserted.")
                     for city, country in FIXTURE],
        history=[Message(role="user", text=INTERNATIONAL),
                 Message(role="assistant", text="Provisional options: Cairo, Egypt; Mumbai, India; Aosta Valley, Italy.")],
    )


def specialist_scope(task_input):
    """Inspect the actual model-facing serialized input, not only Flow state."""
    payload = json.loads(task_input.to_crew_inputs()["task_input"])
    # Check only supporting information, not the user's question or stale retry draft.
    for key in ("message", "pending_request", "research_draft", "research_retry_hint"):
        payload.pop(key, None)
    text = json.dumps(payload, ensure_ascii=False).casefold()
    return {"input_fields": sorted(payload),
            "comparison_scope_applied": bool(payload.get("compare_previous_candidates")),
            "fixture_candidates_in_prompt": [city for city, _ in FIXTURE if city.casefold() in text]}


def checks(name, state, actions, routing, metrics, events, reply):
    """Only routing/state invariants. Never score actual answer accuracy."""
    ctx = state.context
    issues = []
    if routing.get("context_extraction_failed") and not routing.get("context_optional_fallback"):
        issues.append("context_extraction_failed")
    if any(m.get("failed") for m in metrics):
        issues.append("execution_failed")
    expected = {"international": "discovery", "domestic": "discovery",
                "visa_answer": "visa", "hotel_preferences": "hotel", "followup": "discovery"}.get(name)
    if expected and actions != [expected]:
        issues.append("expected_action_missing_or_extra")
    if expected and routing.get("direct_lookup"):
        issues.append("unexpected_direct_lookup")
    if name == "international":
        if not ctx.origin or "dubai" not in ctx.origin.casefold():
            issues.append("origin_not_retained")
        if ctx.destination:
            issues.append("destination_invented")
        if ctx.duration_days != 5:
            issues.append("duration_not_retained")
        if not ctx.travellers or (ctx.travellers.adults, ctx.travellers.children_count,
                                  ctx.travellers.children_ages) != (2, 1, [9]):
            issues.append("party_not_retained")
        if ctx.constraints.max_flight_hours != 4 or not ctx.constraints.direct_flights_only:
            issues.append("flight_constraints_not_retained")
        if not {normalize_country(c) for c in EXCLUDED} <= {normalize_country(c) for c in ctx.constraints.excluded_countries}:
            issues.append("exclusions_not_retained")
    elif name == "domestic":
        if not ctx.origin or "bengaluru" not in ctx.origin.casefold():
            issues.append("origin_not_retained")
        if ctx.duration_days != 4:
            issues.append("duration_not_retained")
        if ctx.travellers and (ctx.travellers.adults is not None or ctx.travellers.children_count is not None):
            issues.append("unsupported_party_composition")
        if ctx.destination:
            issues.append("destination_invented")
        if ctx.constraints.max_flight_hours is not None or ctx.constraints.direct_flights_only:
            issues.append("road_limit_misclassified_as_flight_constraint")
        requirements = " ".join(ctx.notes + ctx.mobility_preferences).casefold()
        if ("domestic" not in requirements
                or not re.search(r"(?:five|5) hours?", requirements)
                or not re.search(r"driv|by car", requirements)):
            issues.append("domestic_road_requirements_not_retained")
    elif name == "visa_missing":
        if actions:
            issues.append("visa_research_before_nationality_confirmation")
        if ctx.passport_nationalities:
            issues.append("nationality_inferred")
        if not ctx.destination or "georgia" not in ctx.destination.casefold():
            issues.append("destination_not_retained")
        if not any(p.action.value == "visa" and p.required_field == "passport_nationalities"
                   for p in state.pending_actions):
            issues.append("visa_clarification_not_resumable")
        if not re.search(r"passport|nationalit|citizen", reply, re.I):
            issues.append("specific_nationality_question_missing")
    elif name == "visa_answer":
        if not ctx.destination or "georgia" not in ctx.destination.casefold():
            issues.append("visa_destination_lost")
        if not ctx.passport_nationalities or not any(normalize_country(x) in {"india", "indian"}
                                                    for x in ctx.passport_nationalities):
            issues.append("nationality_not_retained")
        if not ctx.residence_status or "golden visa" not in ctx.residence_status.casefold():
            issues.append("residence_status_not_retained")
    elif name == "hotel_setup":
        if actions or not ctx.origin or not ctx.destination:
            issues.append("setup_failed")
    elif name == "hotel_preferences":
        prefs = " ".join(ctx.accommodation_preferences).casefold()
        if "parking" not in prefs or not ("vegetarian" in prefs and "breakfast" in prefs):
            issues.append("accommodation_preferences_not_retained")
    elif name == "followup":
        scope = [e for e in events if e["stage"] == "specialist_input_scope"]
        if not scope or not all(city in scope[-1]["fixture_candidates_in_prompt"] for city, _ in FIXTURE):
            issues.append("followup_candidate_scope_missing")
        elif not scope[-1].get("comparison_scope_applied"):
            issues.append("followup_comparison_not_enforced")
    return list(dict.fromkeys(issues))


class QualityDiagnosticRuntime(DiagnosticRuntime):
    def _research(self, action, task_input, *args):
        self.diagnostics.record("specialist_input_scope", action=action.value, **specialist_scope(task_input))
        return super()._research(action, task_input, *args)


def run_case(case, real, diag, repetition):
    from trip_planner.flows.conversation import TripConversation
    shared = simulated_lookup_session(with_flights=False)
    runtime = QualityDiagnosticRuntime(real, diag, shared, simulated_tools={"places", "route"})
    chat = TripConversation(runtime, direct_lookups=shared)
    if case == "followup":
        chat.state = seed_followup()
    rows = []
    for name, message in CASES[case]:
        diag.reset()
        before = chat.state.context.model_dump(mode="json")
        started = perf_counter()
        row = {"case": case, "repetition": repetition, "turn": name, "message": message,
               "context_before": before}
        try:
            with diag.watch_flow():
                result = chat.ask(message)
            row["actions"] = [a.value for a in result.actions]
            row["routing"] = safe_routing(result.routing)
            row["metrics"] = [safe_metric(m) for m in result.metrics]
            # Only synthetic fixture/Concierge output; never external travel results.
            row["reply"] = result.reply[:1500]
            row["issues"] = checks(name, chat.state, row["actions"], row["routing"],
                                   row["metrics"], diag.events, row["reply"])
        except Exception as exc:
            row["issues"] = [type(exc).__name__]
            row["error"] = exception_details(exc)
        row["context_after"] = chat.state.context.model_dump(mode="json")
        row["pending"] = [{"action": p.action.value, "field": p.required_field} for p in chat.state.pending_actions]
        row["diagnostics"] = list(diag.events)
        row["elapsed_seconds"] = round(perf_counter() - started, 3)
        rows.append(row)
        print(f"{case}/{name} [{repetition}]: {row['issues'] or 'PASS'}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Baseline revision, e.g. h1-final or h2b")
    parser.add_argument("--model", help="Identical explicit OpenAI model on both revisions")
    parser.add_argument("--case", choices=CASES, action="append", help="Default: all five cases")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,60}", args.label):
        parser.error("Label must contain only letters, numbers, dots, hyphens or underscores.")
    from trip_planner.llm import LLMOverrides
    from trip_planner.config.settings import get_settings
    from trip_planner.services.conversation_runtime import ConversationRuntime
    diag = RoutingDiagnostics(routing_only=True)

    class CapturingRuntime(ConversationRuntime):
        def _execute(self, *a, **kw):
            output, metric = super()._execute(*a, **kw)
            # Capture before transform validates intent, including proposals
            # rejected by preflight. Never capture tool_arguments or secrets.
            if isinstance(output, ConversationProposal):
                diag.record("synthetic_intent_proposal",
                    execution_type=output.execution_type.value,
                    actions=[a.value for a in output.actions],
                    intent_quote=output.intent_quote[:500],
                    material_context_change=output.material_context_change,
                    replace_trip_location=output.replace_trip_location,
                    resume_pending=output.resume_pending,
                    candidate_limit=output.candidate_limit,
                    compare_previous_candidates=getattr(output, "compare_previous_candidates", False),
                    follow_up_question=output.follow_up_question[:500])
                diag.capture_context_proposal("preflight", output)
            return output, metric

    model = args.model or get_settings().get_model("openai")
    runtime = CapturingRuntime(
        LLMOverrides(provider="openai", model=model, temperature=0.2, max_tokens=8192),
        router_overrides=LLMOverrides(provider="openai", model=model, temperature=0, max_tokens=4096),
        max_iter=8)
    path = Path("artifacts/benchmarks") / f"quality-routing-{args.label}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for repetition in range(1, args.repeats + 1):
        for case in args.case or CASES:
            rows.extend(run_case(case, runtime, diag, repetition))
            artifact = {"mode": "synthetic_routing_only", "label": args.label, "provider": "openai",
                "model": model, "router_temperature": 0, "turns": rows,
                "summary": {"turns": len(rows), "failures": sum(bool(r["issues"]) for r in rows),
                    "actual_travel_provider_requests": 0, "actual_flight_credits": 0,
                    "limitations": "No actual specialist research or answer quality evaluated."}}
            path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Artifact: {path}")
    return int(any(r["issues"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())