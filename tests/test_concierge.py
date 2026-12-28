"""OBS-023/024/025. No real provider calls."""
from datetime import date, datetime, timezone
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from trip_planner.models.conversation import (
    Capability, ConversationProposal, ConversationState, PendingAction,
    RouterDecision, RouterInput, TripContext,
)
from trip_planner.models.research import ResearchBudget
from trip_planner.services.conversation_policy import normalize_flight_hours, prepare_decision
from trip_planner.services.structured_output import (
    material_flag_only, can_research_advisory_transport, combined_decision,
    validate_context_rows,
)
from trip_planner.services.direct_lookup import DirectLookupSession
from trip_planner.services.live_research import LiveResearchSession, LiveToolPolicy
from trip_planner.services.maps_experience_route import MapsExperienceRouteResponse
from trip_planner.services.research import ResearchSession

TODAY = date(2026, 12, 28)
EXCURSION = "Would a day trip from Tbilisi, Georgia to Stepantsminda, Georgia be practical for our family? Compare driving time, road restrictions and trade-offs."


def context():
    return TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia",
                       duration_days=5)


def inp(message=EXCURSION, ctx=None, pending=()):
    return RouterInput(context=ctx if ctx is not None else context(), message=message,
        recent_messages=[], candidate_names=[], available_reports=[], current_date=TODAY,
        pending_actions=list(pending))


def proposal(**changes):
    return ConversationProposal(**({"execution_type": "specialist", "actions": ["transport"],
        "intent_quote": EXCURSION, "material_context_change": True} | changes))


class AdvisoryTests(TestCase):
    def test_false_material_flag_is_advisory_for_scoped_transport_only(self):
        p = proposal()
        self.assertTrue(material_flag_only(p))
        self.assertTrue(can_research_advisory_transport(p, inp()))
        self.assertTrue(p.material_context_change)

    def test_other_modes_do_not_bypass_required_context(self):
        for p in (proposal(actions=["hotel"]), proposal(actions=["visa"]),
                  proposal(actions=["itinerary"]), proposal(actions=["transport", "hotel"]),
                  proposal(execution_type="tool", tool_name="route", response_mode="direct_render",
                           tool_arguments="{}"), proposal(replace_trip_location=True),
                  proposal(resume_pending=True), proposal(updates=[
                      {"field": "start_date", "values": ["2027-02-15"], "quote": "travel"}])):
            with self.subTest(p=p):
                self.assertFalse(can_research_advisory_transport(p, inp()))
        self.assertFalse(can_research_advisory_transport(proposal(), inp(ctx=TripContext())))

    def test_matching_pending_action_and_explicit_replacement_retain_guard(self):
        pending = PendingAction(action="transport", required_field="destination",
            question="Where?", request="Plan travel")
        self.assertFalse(can_research_advisory_transport(proposal(), inp(pending=[pending])))
        self.assertFalse(material_flag_only(proposal(resume_pending=True)))
        self.assertFalse(material_flag_only(proposal(replace_trip_location=True)))

    def test_real_proposed_hard_row_cannot_become_advisory(self):
        p = proposal(updates=[{"field": "max_flight_hours", "values": ["6"], "quote": "maximum 240 minutes"}])
        self.assertFalse(material_flag_only(p))
        self.assertFalse(can_research_advisory_transport(p, inp()))


class DurationTests(TestCase):
    def test_provider_variants(self):
        for value in ("4", "4 hours", "4.0 hrs", "240 minutes", "240 min", "4h"):
            with self.subTest(value=value):
                self.assertEqual(normalize_flight_hours(value, "maximum 240 minutes per direction"), 4.0)
        self.assertEqual(normalize_flight_hours("3.5 hours", "at most 3.5 hours"), 3.5)
        self.assertEqual(normalize_flight_hours("4", "within four hours"), 4.0)
        self.assertEqual(normalize_flight_hours("100 min", "max 100 minutes"), 100 / 60)

    def test_nonmatching_or_ambiguous_values_fail_closed(self):
        for value, quote in [
            ("5 hours", "maximum 240 minutes"), ("4 minutes", "maximum 240 minutes"),
            ("240", "maximum 240 minutes"), ("4 days", "maximum 4 hours"),
            ("4", "4 adults and 3 hours"), ("4", "maximum 4 hours or 5 hours"),
            ("nan", "4 hours"), ("0", "0 hours"), ("-4", "4 hours"),
            ("4", "limit 4"), ("4", "4.5 hours"), ("4", "240 minutes and 5 hours"),
            ("4", "-4 hours"), ("200 min", "1,200 minutes"),
        ]:
            with self.subTest(value=value, quote=quote):
                with self.assertRaises(ValueError):
                    normalize_flight_hours(value, quote)

    def test_exact_gemini_update_passes_domain_policy(self):
        msg = "Create an itinerary with nonstop flights, maximum 240 minutes per direction."
        p = ConversationProposal(execution_type="specialist", actions=["itinerary"],
            material_context_change=True, intent_quote=msg, updates=[
                {"field": "direct_flights_only", "values": ["true"], "quote": "nonstop flights"},
                {"field": "max_flight_hours", "values": ["4 hours"], "quote": "maximum 240 minutes per direction"}])
        rows, rejected = validate_context_rows(p, msg, context=context())
        d = combined_decision(p, context(), validated=rows, rejected=rejected)
        adapter = RouterDecision(**d.model_dump(exclude={"material_context_change",
            "context_extraction_required", "context_extraction_optional", "replace_trip_location"}))
        result, _, routing = prepare_decision(ConversationState(context=context()), adapter,
            msg, TODAY, split=True, pre_rejected=rejected)
        self.assertEqual(result.context.constraints.max_flight_hours, 4.0)
        self.assertTrue(result.context.constraints.direct_flights_only)
        self.assertEqual(result.actions, ["itinerary"])
        self.assertFalse(routing["rejected_updates"])


class ScopedResearchTests(TestCase):
    def test_restricted_route_only_and_explicit_endpoints(self):
        policy = LiveToolPolicy(maps=True, no_model_training_confirmed=True, current_message_routes_only=True)
        shared = DirectLookupSession(flight_limit=1, maps_limit=3)
        session = ResearchSession("chat_transport", "test", ResearchBudget())
        live = LiveResearchSession(session, shared, policy, Capability.TRANSPORT,
                                   ConversationState(context=context()), EXCURSION)
        self.assertEqual(live.limits, {"route": 2})
        route = MapsExperienceRouteResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
            origin="Tbilisi, Georgia", destination="Stepantsminda, Georgia", travel_mode="DRIVE",
            distance_meters=152000, duration_seconds=10766,
            request_link="https://www.google.com/maps/dir/?api=1", warnings=[])
        with patch("trip_planner.services.live_research.compute_experience_route", return_value=route) as maps, \
             patch("trip_planner.services.live_research.search_flights") as flights, \
             patch("trip_planner.services.live_research.search_places") as places:
            self.assertEqual(live.route("Dubai", "Stepantsminda")["status"], "error")
            self.assertEqual(live.route("Tbilisi, Armenia", "Stepantsminda")["status"], "error")
            maps.assert_not_called()
            self.assertEqual(live.route("Tbilisi, Georgia", "Stepantsminda, Georgia")["status"], "ok")
            self.assertEqual(live.flights({})["status"], "error")
            self.assertEqual(live.places("Tbilisi")["status"], "error")
            maps.assert_called_once()
            flights.assert_not_called()
            places.assert_not_called()
        self.assertEqual(shared.calls["flights"], 0)

    def test_policy_cannot_enable_fares_in_restricted_mode(self):
        with self.assertRaises(ValueError):
            LiveToolPolicy(maps=True, flights=True, no_model_training_confirmed=True,
                paid_flight_subscription_confirmed=True, current_message_routes_only=True)


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class RuntimeTests(TestCase):
    def test_observed_openai_flag_only_does_not_retry_or_mutate(self):
        from trip_planner.llm import LLMOverrides
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", return_value=(proposal(), {
                 "token_usage": {"successful_requests": 1}})) as execute:
            d, metric = runtime.interpret(inp())
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(metric["context_advisory_transport"])
        self.assertFalse(d.context_extraction_required)
        self.assertFalse(d.updates)
        self.assertEqual(d.actions, ["transport"])

    def test_flag_only_nontransport_not_repaired_and_stays_blockable(self):
        from trip_planner.llm import LLMOverrides
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        msg = "Change my dates and compare hotels"
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", return_value=(proposal(actions=["hotel"], intent_quote=msg), {
                 "token_usage": {"successful_requests": 1}})) as execute:
            d, metric = runtime.interpret(inp(msg))
        self.assertEqual(execute.call_count, 1)
        self.assertFalse(metric["context_advisory_transport"])
        self.assertTrue(d.context_extraction_required)
        self.assertTrue(d.material_context_change)

    def test_flow_passes_restricted_policy_and_does_not_retain_advisory_report(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.transportation import TransportationReport
        outer = self

        class Runtime:
            def interpret(self, task_input):
                d = combined_decision(proposal(material_context_change=False), task_input.context)
                return d, {"stage": "understand_turn", "context_advisory_transport": True}

            def research_with_live_tools(self, action, task_input, shared, policy, state):
                outer.assertEqual(action, Capability.TRANSPORT)
                outer.assertEqual(task_input.message, EXCURSION)
                outer.assertFalse(policy.flights)
                outer.assertTrue(policy.current_message_routes_only)
                outer.assertEqual(task_input.context, context())
                session = ResearchSession("chat_transport", "test", ResearchBudget())
                return TransportationReport(), session, {"stage": "chat_transport"}

        policy = LiveToolPolicy(maps=True, flights=True, no_model_training_confirmed=True,
                               paid_flight_subscription_confirmed=True)
        chat = TripConversation(Runtime(), current_date=TODAY,
            direct_lookups=DirectLookupSession(flight_limit=1, maps_limit=2), live_policy=policy)
        chat.state.context = context()
        result = chat.ask(EXCURSION)
        self.assertEqual(result.actions, ["transport"])
        self.assertTrue(result.routing["context_advisory_transport"])
        self.assertEqual(chat.state.context, context())
        self.assertNotIn("transport", chat.state.reports)