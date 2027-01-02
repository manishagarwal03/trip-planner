"""Diagnostic-only helpers for the synthetic Phase 3.3F benchmark.

Never serialize raw validation inputs, provider payloads, prompts or tool arguments.
Explicit synthetic-only proposal capture below is the sole exception for model rows.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import re
import traceback
from types import SimpleNamespace
from unittest.mock import patch


_ROUTING_SCALARS = (
    "research_reused", "retained_view", "synthesis_status",
    "intent_guard_used", "execution_type", "lookup_rejected", "direct_lookup",
    "specialist_live_lookup", "response_mode_requested", "response_mode_applied",
    "llm_bypassed", "context_extraction_required", "context_extraction_performed",
    "context_extraction_failed", "replace_trip_location",
    "context_extraction_optional", "context_optional_fallback", "context_handled_inline", "context_advisory_transport",
    "context_provisional_itinerary",
)
_ROUTING_LISTS = (
    "proposed_actions", "requested_actions", "accepted_actions", "pending_actions",
    "applied_fields", "resumed_actions", "invalidated_reports",
)


def safe_routing(routing):
    """Extract only the known routing contract, not arbitrary nested metadata."""
    result = {k: routing[k] for k in _ROUTING_SCALARS
              if k in routing and isinstance(routing[k], (str, bool))}
    if routing.get("research_scope") in {"hotel_compare", "budget_estimate", "activities_only", "hotel_activities"}:
        result["research_scope"] = routing["research_scope"]
    if routing.get("reference_outcome") in {"hotel_pick", "hotel_activities", "budget_recap", "activity_scope_needed", "activity_destination", "value_unresolved", "hotel_reference", "reference_unclear", "recap", "recap_unavailable", "comparison_offer", "accepted_hotel_offer"}:
        result["reference_outcome"] = routing["reference_outcome"]
    if type(routing.get("presentation_table_count")) is int and 0 < routing["presentation_table_count"] <= 4:
        result["presentation_table_count"] = routing["presentation_table_count"]
    if type(routing.get("presentation_takeaway")) is bool:
        result["presentation_takeaway"] = routing["presentation_takeaway"]
    for key, limit in (("presentation_link_groups", 30), ("presentation_chart_count", 4)):
        if type(routing.get(key)) is int and 0 <= routing[key] <= limit:
            result[key] = routing[key]
    for k in _ROUTING_LISTS:
        if isinstance(routing.get(k), list):
            result[k] = [v for v in routing[k] if isinstance(v, str)]
    for k, fields in (("blocked", ("action", "field")),
                      ("rejected_updates", ("field", "reason"))):
        if isinstance(routing.get(k), list):
            result[k] = [
                {f: v[f] for f in fields if isinstance(v.get(f), str)}
                for v in routing[k] if isinstance(v, dict)
            ]
    return result


def exception_details(exc):
    """Pydantic schema locations/types only; never str(exc), input, ctx or msg."""
    chain = []
    seen = set()
    while exc is not None and id(exc) not in seen and len(chain) < 5:
        seen.add(id(exc))
        item = {"type": type(exc).__name__}
        errors = getattr(exc, "errors", None)
        if callable(errors):
            try:
                item["validation_errors"] = [
                    {"loc": [p if isinstance(p, int) or (
                        isinstance(p, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}", p)
                    ) else "<redacted>" for p in e.get("loc", ())],
                     "type": e.get("type", "unknown")}
                    for e in errors(include_url=False, include_context=False,
                                    include_input=False)
                ]
            except (TypeError, ValueError):
                # A non-Pydantic exception may expose a different errors API.
                pass
        item["frames"] = [
            {"file": Path(f.filename).name, "function": f.name, "line": f.lineno}
            for f in traceback.extract_tb(exc.__traceback__)[-12:]
        ]
        chain.append(item)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return chain



def context_snapshot(state):
    """Only known context fields for these hard-coded synthetic benchmark turns."""
    if state is None:
        return {}
    ctx = state.context
    return {
        k: getattr(ctx, k) for k in ("origin", "destination", "destination_country",
                                    "base_city", "places_of_interest", "duration_days",
                                    "itinerary_pace", "accommodation_preferences")
    } | {
        "start_date": ctx.start_date.isoformat() if ctx.start_date else None,
        "return_date": ctx.return_date.isoformat() if ctx.return_date else None,
        "travellers": ctx.travellers.model_dump(mode="json") if ctx.travellers else None,
        "max_flight_hours": ctx.constraints.max_flight_hours,
        "direct_flights_only": ctx.constraints.direct_flights_only,
        "pending_actions": [{"action": p.action.value, "field": p.required_field}
                            for p in state.pending_actions],
        "available_reports": list(state.reports),
    }


class RoutingDiagnostics:
    def __init__(self, *, routing_only=False):
        self.routing_only = routing_only
        self.events = []

    def reset(self):
        self.events = []

    def record(self, stage, **fields):
        self.events.append({"stage": stage, **fields})

    def capture_context_proposal(self, attempt, proposal):
        """Opt-in for fixed synthetic benchmark only; never live/user conversations."""
        if not self.routing_only:
            raise ValueError("Raw proposal capture requires routing-only benchmark")
        self.record("synthetic_context_rows", attempt=attempt,
                    rows=[{"field": row.field[:80],
                           "values": [v[:200] for v in row.values[:20]],
                           "quote": row.quote[:500], "quote_length": len(row.quote),
                           "clear": row.clear}
                          for row in proposal.updates[:24]])

    def failed(self, stage, exc):
        self.record(stage, error=exception_details(exc))

    def proposal(self, task_input, decision, metric):
        message = task_input.message
        quote = decision.intent_quote
        normalize = lambda s: " ".join(s.casefold().replace("’", "'").split())
        self.record(
            "router_proposal",
            execution_type=decision.execution_type,
            proposed_actions=[a.value for a in decision.actions],
            intent_quote_present=bool(quote),
            intent_quote_matches=bool(quote and normalize(quote) in normalize(message)),
            resume_pending=decision.resume_pending,
            resume_pending_ignored=metric.get("resume_pending_ignored", False),
            material_context_change_proposed=metric.get("material_context_change_proposed"),
            material_flag_only=metric.get("material_flag_only", False),
            context_advisory_transport=metric.get("context_advisory_transport", False),
            tool_name=decision.tool_name if decision.tool_name in (
                "places", "route", "matrix", "flights") else None,
            response_mode=decision.response_mode,
            candidate_limit=decision.candidate_limit,
            proposed_update_fields=[u.field.value for u in getattr(decision, "updates", [])],
            context_extraction_required=getattr(decision, "context_extraction_required", False),
            context_extraction_optional=getattr(decision, "context_extraction_optional", False),
            context_handled_inline=metric.get("context_handled_inline", False),
            material_context_change=getattr(decision, "material_context_change", False),
            context_initial_rejected_count=metric.get("context_initial_rejected_count", 0),
            context_unchanged_fields=metric.get("context_unchanged_fields", []),
            context_rejected_updates=metric.get("context_rejected_updates", []),
            replace_trip_location=getattr(decision, "replace_trip_location", False),
            structured_attempts=metric.get("structured_attempts", 1),
            failed_structured_attempts=metric.get("failed_structured_attempts", 0),
            unreported_usage_attempts=metric.get("unreported_usage_attempts", 0),
            structured_errors=metric.get("structured_errors", []),
            failed=metric.get("failed", False),
            follow_up_present=bool(decision.follow_up_question),
            available_live_tools=task_input.available_live_tools,
            token_usage={k: v for k, v in metric.get("token_usage", {}).items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)},
            elapsed_seconds=metric.get("elapsed_seconds", 0),
        )
        # Synthetic test messages only; no specialist/provider payload goes here.
        if self.routing_only and not decision.actions and decision.follow_up_question:
            self.events[-1]["proposed_clarification"] = decision.follow_up_question[:500]

    @contextmanager
    def watch_flow(self):
        """Wrap policy boundaries without altering the production Flow."""
        from trip_planner.flows import conversation as flow_module

        def wrap(name, original):
            def observed(*args, **kwargs):
                self.record(name + "_started")
                try:
                    result = original(*args, **kwargs)
                except Exception as exc:
                    self.failed(name, exc)
                    raise
                if name == "prepare_decision":
                    decision, _, routing = result
                    self.record(name, routing=safe_routing(routing),
                                proposed_context=context_snapshot(SimpleNamespace(
                                    context=decision.context, pending_actions=[], reports={})))
                elif name == "resolve_route":
                    actions, blocked = result
                    self.record(name, accepted_actions=[a.value for a in actions],
                                blocked=[{"action": p.action.value, "field": p.required_field}
                                         for p in blocked])
                elif name == "validate_lookup":
                    self.record(name, kind=result.kind, action=result.action.value)
                else:
                    self.record(name + "_completed")
                return result
            return observed

        with ExitStack() as stack:
            for name in ("prepare_decision", "apply_context", "resolve_route", "validate_lookup"):
                stack.enter_context(patch.object(flow_module, name, wrap(name, getattr(flow_module, name))))
            yield


class DiagnosticRuntime:
    """Delegate the combined Concierge to the real runtime; simulate specialists."""
    def __init__(self, real, diagnostics, shared, *, simulated_tools):
        self.real = real
        self.diagnostics = diagnostics
        self.shared = shared
        self.simulated_tools = simulated_tools

    def interpret(self, task_input):
        self.diagnostics.record("interpret_started",
                                available_live_tools=task_input.available_live_tools)
        try:
            decision, metric = self.real.interpret(task_input)
        except Exception as exc:
            self.diagnostics.failed("interpret", exc)
            raise
        self.diagnostics.proposal(task_input, decision, metric)
        return decision, metric

    def extract_context(self, task_input):
        self.diagnostics.record("extract_context_started")
        try:
            result, metric = self.real.extract_context(task_input)
        except Exception as exc:
            self.diagnostics.failed("extract_context", exc)
            raise
        self.diagnostics.record("context_proposal",
            proposed_update_fields=[u.field.value for u in result.updates],
            context_initial_rejected_count=metric.get("context_initial_rejected_count", 0),
            context_unchanged_fields=metric.get("context_unchanged_fields", []),
            context_rejected_updates=metric.get("context_rejected_updates", []),
            structured_attempts=metric.get("structured_attempts", 1),
            failed_structured_attempts=metric.get("failed_structured_attempts", 0),
            unreported_usage_attempts=metric.get("unreported_usage_attempts", 0),
            structured_errors=metric.get("structured_errors", []),
            failed=metric.get("failed", False),
            token_usage={k: v for k, v in metric.get("token_usage", {}).items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)},
            elapsed_seconds=metric.get("elapsed_seconds", 0))
        return result, metric

    def _research(self, action, task_input, *args):
        self.diagnostics.record("specialist_entered", action=action.value)
        if not self.diagnostics.routing_only:
            try:
                if args:
                    return self.real.research_with_live_tools(action, task_input, *args)
                return self.real.research(action, task_input)
            except Exception as exc:
                self.diagnostics.failed("specialist_" + action.value, exc)
                raise

        from trip_planner.services.research import ResearchSession
        from trip_planner.tasks.conversation import get_task_definition
        definition = get_task_definition(action)
        session = ResearchSession(definition.name, "synthetic benchmark", definition.budget())

        # Preserve the transient-history marker seen after a successful live
        # specialist run. No provider call, evidence, fare or route is fabricated.
        kind = {"hotel": "places", "transport": "route", "itinerary": "flights"}.get(action.value)
        simulated = bool(kind in self.simulated_tools and self.shared.reserve(kind))
        if simulated:
            session.live = SimpleNamespace(used=True, sources=[], display=lambda text: text)
        self.diagnostics.record("specialist_simulated", action=action.value,
                                simulated_lookup=kind if simulated else None)
        return definition.output_model(limitations=["Diagnostic placeholder; no research performed."]), session, {
            "stage": "chat_" + action.value,
            "elapsed_seconds": 0,
            "status": "simulated",
            "token_usage": {},
            "provider_attempts": 0,
        }

    def research(self, action, task_input):
        return self._research(action, task_input)

    def research_with_live_tools(self, action, task_input, *args):
        return self._research(action, task_input, *args)


def simulated_lookup_session(*, with_flights):
    from trip_planner.services.direct_lookup import DirectLookupSession

    class NoProviderLookups(DirectLookupSession):
        def execute(self, request):
            elements = (len(request.params.origins) *
                        len(request.params.destinations or request.params.origins)
                        if request.kind == "matrix" else 0)
            allowed = self.reserve(request.kind, elements)
            return "Diagnostic placeholder; no lookup performed.", {
                "stage": "direct_" + request.kind,
                "status": "simulated" if allowed else "denied",
                "provider_attempts": 0,
                "elapsed_seconds": 0,
                "token_usage": {},
            }

    return NoProviderLookups(maps_limit=5, flight_limit=int(with_flights))