"""No live network calls. Integration test needs the project's CrewAI install."""
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import json

from pydantic import BaseModel, ValidationError
from scripts.benchmark_agent_tools import build_messages, run
from scripts.routing_diagnostics import (
    DiagnosticRuntime, RoutingDiagnostics, exception_details, safe_routing,
    simulated_lookup_session,
)
from trip_planner.models.conversation import (
    ConversationState, ContextUpdate, RouterDecision, TurnResult, CombinedTurnDecision,
)


class DiagnosticTests(TestCase):
    def test_validation_error_without_details_or_input(self):
        class Input(BaseModel):
            duration_days: int
        try:
            Input(duration_days="SECRET_PROVIDER_CONTENT")
        except ValidationError as exc:
            result = exception_details(exc)
        self.assertEqual(result[0]["validation_errors"][0]["loc"], ["duration_days"])
        self.assertEqual(result[0]["validation_errors"][0]["type"], "int_parsing")
        self.assertNotIn("SECRET_PROVIDER_CONTENT", json.dumps(result))
        self.assertTrue(result[0]["frames"])

    def test_safe_routing_nested_allowlist(self):
        safe = safe_routing({
            "proposed_actions": ["transport"], "accepted_actions": [],
            "blocked": [{"action": "transport", "field": "destination", "raw": "SECRET"}],
            "rejected_updates": [{"field": "destination", "reason": "ValueError", "raw": "SECRET"}],
            "raw": "SECRET",
        })
        self.assertEqual(safe["blocked"], [{"action": "transport", "field": "destination"}])
        self.assertEqual(safe["proposed_actions"], ["transport"])
        self.assertNotIn("SECRET", json.dumps(safe))

    def test_simulated_benchmark_does_not_assert_tool_usage(self):
        class Chat:
            state = ConversationState()
            direct_lookups = SimpleNamespace(metrics=lambda: {
                "calls": {"flights": 1}, "estimated_flight_credits": 2})
            def ask(self, message):
                return TurnResult(reply="PLACEHOLDER_RESEARCH", actions=["itinerary"],
                                  routing={"accepted_actions": ["itinerary"]})
        diagnostics = RoutingDiagnostics(routing_only=True)
        with TemporaryDirectory() as d, patch.object(diagnostics, "watch_flow", side_effect=nullcontext):
            path = Path(d) / "test.json"
            summary = run(Chat(), [("plan", "itinerary", ("flights",))],
                          path, diagnostics=diagnostics)
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["actual_flight_credits"], 0)
            self.assertEqual(summary["simulated_lookup_budget"]["calls"]["flights"], 1)
            self.assertNotIn("PLACEHOLDER_RESEARCH", path.read_text())

    def test_router_metric_survives_failed_turn(self):
        class Chat:
            state = ConversationState()
            direct_lookups = SimpleNamespace(metrics=lambda: {})
            def ask(self, message):
                diagnostics.record("router_proposal", elapsed_seconds=2,
                                   token_usage={"successful_requests": 1, "total_tokens": 123})
                raise ValueError("SECRET")
        diagnostics = RoutingDiagnostics(routing_only=True)
        with TemporaryDirectory() as d, patch.object(diagnostics, "watch_flow", side_effect=nullcontext):
            path = Path(d) / "test.json"
            summary = run(Chat(), [("plan", "itinerary", ())], path, diagnostics=diagnostics)
            self.assertEqual(summary["llm_calls"], 1)
            self.assertEqual(summary["total_tokens"], 123)
            self.assertNotIn("SECRET", path.read_text())

    def test_proposal_quote_match_and_field_names(self):
        diagnostic = RoutingDiagnostics(routing_only=True)
        decision = RouterDecision(execution_type="specialist", actions=["transport"],
                                  intent_quote="Compare  driving time")
        diagnostic.proposal(SimpleNamespace(message="Compare driving time",
                            available_live_tools=["route"]), decision, {})
        self.assertTrue(diagnostic.events[0]["intent_quote_matches"])
        self.assertNotIn("Compare", json.dumps(diagnostic.events))


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class RoutingIntegrationTests(TestCase):
    def test_real_flow_with_simulated_specialists(self):
        from trip_planner.flows.conversation import TripConversation

        class FakeConcierge:
            def interpret(self, task_input):
                msg = task_input.message
                if msg.startswith("I am planning"):
                    updates = [ContextUpdate(field="origin", values=["Dubai"], quote="from Dubai"),
                               ContextUpdate(field="destination", values=["Tbilisi"], quote="to Tbilisi"),
                               ContextUpdate(field="destination_country", values=["Georgia"], quote="Georgia"),
                               ContextUpdate(field="duration_days", values=["5"], quote="five-day"),
                               ContextUpdate(field="adults", values=["2"], quote="two adults"),
                               ContextUpdate(field="children_count", values=["1"], quote="one nine-year-old child"),
                               ContextUpdate(field="children_ages", values=["9"], quote="one nine-year-old child")]
                    return CombinedTurnDecision(execution_type="direct_reply", reply="Recorded.",
                        context_extraction_required=True, material_context_change=True,
                        intent_quote=msg, updates=updates), {"stage":"understand_turn"}
                action = ("hotel" if msg.startswith("Compare and recommend") else
                          "transport" if msg.startswith("Would a day trip") else "itinerary")
                if action == "hotel":
                    updates = [ContextUpdate(field="accommodation_preferences",
                        values=["parking", "vegetarian breakfast"], quote="parking and vegetarian breakfast")]
                elif action == "transport":
                    updates = []
                else:
                    updates = [ContextUpdate(field="start_date", values=["2027-02-15"], quote="departing 2027-02-15"),
                               ContextUpdate(field="return_date", values=["2027-02-19"], quote="returning 2027-02-19"),
                               ContextUpdate(field="itinerary_pace", values=["relaxed"], quote="relaxed"),
                               ContextUpdate(field="base_city", values=["Tbilisi"], quote="based in Tbilisi"),
                               ContextUpdate(field="places_of_interest", values=["Rike Park", "Kazbegi"], quote="Include Rike Park and a possible Kazbegi excursion"),
                               ContextUpdate(field="max_flight_hours", values=["4"], quote="maximum 240 minutes per direction"),
                               ContextUpdate(field="direct_flights_only", values=["true"], quote="nonstop only")]
                return CombinedTurnDecision(execution_type="specialist", actions=[action], intent_quote=msg,
                    context_extraction_required=bool(updates), context_extraction_optional=action=="hotel",
                    material_context_change=action=="itinerary", updates=updates), {"stage":"understand_turn"}
            def extract_context(self, task_input):
                raise AssertionError("Separate extractor must not run in production combined flow")
            def research(self, *args):
                raise AssertionError("Real specialist must not be called")
            def research_with_live_tools(self, *args):
                raise AssertionError("Real live specialist must not be called")

        diagnostic = RoutingDiagnostics(routing_only=True)
        shared = simulated_lookup_session(with_flights=True)
        runtime = DiagnosticRuntime(FakeConcierge(), diagnostic, shared,
                                    simulated_tools={"places", "route", "flights"})
        from datetime import date
        chat = TripConversation(runtime, current_date=date(2026, 12, 28), direct_lookups=shared)
        with TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            summary = run(chat, build_messages("2027-02-15", "2027-02-19"),
                          path, diagnostics=diagnostic)
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["actual_provider_requests"], 0)
            self.assertEqual([r["actions"] for r in json.loads(path.read_text())["turns"]],
                             [[], ["hotel"], ["transport"], ["itinerary"]])
            self.assertEqual(chat.state.history[-1].text,
                             "Live specialist results were displayed; provider content is not retained.")
            self.assertEqual(dict(shared.calls), {"places": 1, "route": 1, "flights": 1})
            self.assertEqual(summary["context_extraction_turns"], 3)
            self.assertEqual(summary["context_llm_calls"], 0)
            self.assertEqual(summary["combined_concierge_turns"], 4)
            self.assertEqual(chat.state.context.accommodation_preferences, ["parking", "vegetarian breakfast"])
