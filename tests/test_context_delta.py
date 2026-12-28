"""3.3F.4 regression tests: deterministic policy, and actual Flow with fake runtime."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from pydantic import ValidationError
from trip_planner.models.conversation import (
    ContextExtraction, ContextExtractionInput, ContextExtractionProposal,
    ContextUpdate, IntentDecision, IntentProposal, PartialTravellerGroup, TripContext,
)
from trip_planner.services.conversation_policy import (
    can_continue_without_context, has_material_context_rejection, prepare_decision,
)
from trip_planner.services.structured_output import validate_context_rows
from scripts.routing_diagnostics import RoutingDiagnostics

TODAY = date(2026, 12, 28)


def confirmed():
    return TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia",
                       duration_days=5, travellers=PartialTravellerGroup(adults=2,
                           children_count=1, children_ages=[9]))


def intent(action="hotel", *, required=True, optional=True, **kwargs):
    return IntentDecision(execution_type="specialist", actions=[action], intent_quote="request",
                          context_extraction_required=required, context_extraction_optional=optional,
                          **kwargs)


class ContextDeltaTests(TestCase):
    def test_current_message_is_separate_from_reference_and_retry_hint(self):
        message = "Create a relaxed itinerary with Rike Park."
        inputs = ContextExtractionInput(context=confirmed(), message=message, current_date=TODAY,
                                        retry_hint="Correct itinerary_pace only").to_crew_inputs()
        self.assertEqual(inputs["latest_message"], message)
        self.assertNotIn(message, inputs["confirmed_context"])
        self.assertNotIn(message, inputs["extraction_scope"])
        self.assertIn("Dubai", inputs["confirmed_context"])
        self.assertIn("Correct itinerary_pace only", inputs["extraction_scope"])

    def test_repeat_old_fields_do_not_trigger_quote_repair(self):
        rows = ContextExtractionProposal(updates=[
            {"field":"origin", "values":["Dubai"], "quote":"old origin"},
            {"field":"destination", "values":["Tbilisi, Georgia"], "quote":"previous trip"},
            {"field":"duration_days", "values":["5"], "quote":""},
            {"field":"adults", "values":["2"], "quote":"previous party"},
            {"field":"children_ages", "values":["9"], "quote":"old child age"},
            {"field":"accommodation_preferences", "values":["parking"], "quote":"parking"},
        ])
        unchanged = []
        result, rejected = validate_context_rows(rows, "Hotels with parking", context=confirmed(),
                                                  unchanged=unchanged)
        self.assertEqual([u.field.value for u in result.updates], ["accommodation_preferences"])
        self.assertEqual(len(unchanged), 5)
        self.assertFalse(rejected)

    def test_changed_hard_values_still_require_grounding(self):
        rows = ContextExtractionProposal(updates=[
            {"field":"destination", "values":["Yerevan"], "quote":"previous trip"},
            {"field":"adults", "values":["3"], "quote":"previous party"},
            {"field":"children_count", "values":["1"], "quote":"clear", "clear":True},
        ])
        unchanged = []
        result, rejected = validate_context_rows(rows, "Find hotels", context=confirmed(), unchanged=unchanged)
        self.assertFalse(result.updates)
        self.assertFalse(unchanged)
        self.assertEqual(len(rejected), 3)
        self.assertTrue(has_material_context_rejection(rejected))

    def test_missing_country_is_not_a_noop(self):
        ctx = confirmed().model_copy(update={"destination_country": None})
        result, rejected = validate_context_rows(ContextExtractionProposal(updates=[
            {"field":"destination", "values":["Tbilisi, Georgia"], "quote":"Tbilisi, Georgia"}]),
            "Tbilisi, Georgia", context=ctx)
        self.assertEqual(len(result.updates), 1)
        self.assertFalse(rejected)

    def test_optional_gate_accepts_only_nonessential_research(self):
        self.assertTrue(can_continue_without_context(intent(), confirmed()))
        self.assertTrue(can_continue_without_context(intent("transport"), confirmed(),
            [{"field":"mobility_preferences", "reason":"ungrounded_quote"}]))
        self.assertFalse(can_continue_without_context(intent(), TripContext()))
        self.assertFalse(can_continue_without_context(intent(optional=False), confirmed()))
        self.assertFalse(can_continue_without_context(intent(), confirmed(),
            [{"field":"start_date","reason":"ungrounded_quote"}]))
        self.assertFalse(can_continue_without_context(intent(), confirmed(),
            proposed_updates=[ContextUpdate(field="adults", values=["3"], quote="3 adults")]))

    def test_optional_cannot_authorize_replacement_resume_or_itinerary(self):
        for kwargs in ({"replace_trip_location": True}, {"resume_pending": True}):
            with self.assertRaises(ValidationError):
                intent(**kwargs)
        for action in ("itinerary", "visa", "discovery", "complete"):
            with self.assertRaises(ValidationError):
                intent(action)
        with self.assertRaises(ValidationError):
            intent(required=False)

    def test_only_hard_rejections_block_material_execution(self):
        self.assertFalse(has_material_context_rejection([{"field":"itinerary_pace"}]))
        self.assertTrue(has_material_context_rejection([{"field":"start_date"}]))
        self.assertTrue(has_material_context_rejection([{"field":"max_flight_hours"}]))
        self.assertTrue(has_material_context_rejection([{"field":"unknown_field"}]))

    def test_raw_diagnostics_opt_in_and_routing_only(self):
        proposal = ContextExtractionProposal(updates=[
            {"field":"base_city","values":["Tbilisi"],"quote":"based in Tbilisi"}])
        live = RoutingDiagnostics()
        with self.assertRaises(ValueError):
            live.capture_context_proposal("initial", proposal)
        self.assertFalse(live.events)
        synthetic = RoutingDiagnostics(routing_only=True)
        self.assertFalse(synthetic.events)
        synthetic.capture_context_proposal("initial", proposal)
        self.assertEqual(synthetic.events[0]["rows"][0]["quote"], "based in Tbilisi")

    def test_itinerary_delta_keeps_old_traveller_details(self):
        from trip_planner.models.conversation import ConversationState, RouterDecision
        message = ("Create a relaxed five-day itinerary based in Tbilisi, Georgia. "
                   "Include Rike Park and a possible Kazbegi excursion. "
                   "Departing 2027-02-15, nonstop only, maximum 240 minutes per direction.")
        rows = ContextExtractionProposal(updates=[
            {"field":"origin", "values":["Dubai"], "quote":"old origin"},
            {"field":"duration_days", "values":["5"], "quote":"five-day"},
            {"field":"itinerary_pace","values":["relaxed"],"quote":"relaxed"},
            {"field":"base_city","values":["Tbilisi"],"quote":"based in Tbilisi"},
            {"field":"places_of_interest","values":["Rike Park", "Kazbegi"],"quote":"Include Rike Park and a possible Kazbegi excursion"},
            {"field":"start_date","values":["2027-02-15"],"quote":"Departing 2027-02-15"},
            {"field":"direct_flights_only","values":["true"],"quote":"nonstop only"},
            {"field":"max_flight_hours","values":["4"],"quote":"maximum 240 minutes per direction"},
        ])
        state = ConversationState(context=confirmed())
        result, rejected = validate_context_rows(rows, message, context=state.context)
        self.assertFalse(rejected)
        decision, _, routing = prepare_decision(state, RouterDecision(actions=["itinerary"],
            intent_quote=message, updates=result.updates), message, TODAY, split=True)
        self.assertEqual(decision.context.travellers, state.context.travellers)
        self.assertEqual(decision.context.itinerary_pace, "relaxed")
        self.assertEqual(decision.context.base_city, "Tbilisi")
        self.assertEqual(decision.context.places_of_interest, ["Rike Park", "Kazbegi"])
        self.assertEqual(decision.context.start_date, date(2027, 2, 15))
        self.assertTrue(decision.context.constraints.direct_flights_only)
        self.assertEqual(decision.context.constraints.max_flight_hours, 4)
        self.assertFalse(routing["rejected_updates"])


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class FlowContextGateTests(TestCase):
    def make_chat(self, *, action="hotel", optional=False, required=True,
                  updates=None, rejected=None, error=False):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.services.direct_lookup import DirectLookupSession
        from trip_planner.services.live_research import LiveToolPolicy
        from trip_planner.models.hotel import HotelResearchReport
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession
        from trip_planner.services.conversation_runtime import StructuredExecutionError

        class Runtime:
            extracted = 0
            general = 0
            live = 0
            def interpret(self, inp):
                return IntentDecision(execution_type="specialist", actions=[action],
                    intent_quote=inp.message, context_extraction_required=required,
                    context_extraction_optional=optional), {"stage":"understand_turn"}

            def extract_context(self, inp):
                self.extracted += 1
                metric = {"stage":"extract_context", "context_rejected_updates":rejected or []}
                if error:
                    raise StructuredExecutionError(metric | {"failed":True})
                return ContextExtraction(updates=updates or []), metric

            def research(self, action, inp):
                self.general += 1
                return HotelResearchReport(), ResearchSession("hotel","test",ResearchBudget()), {"stage":"chat_hotel"}

            def research_with_live_tools(self, *args):
                self.live += 1
                return self.research(*args[:2])

        runtime = Runtime()
        chat = TripConversation(runtime, current_date=TODAY,
            live_policy=LiveToolPolicy(maps=True, no_model_training_confirmed=True),
            direct_lookups=DirectLookupSession(maps_limit=1))
        chat.state.context = confirmed()
        return chat, runtime

    def test_hotel_lookup_skips_extraction(self):
        chat, runtime = self.make_chat(required=False)
        result = chat.ask("Compare hotels with parking")
        self.assertEqual(result.actions, ["hotel"])
        self.assertEqual(runtime.extracted, 0)
        self.assertEqual(runtime.live, 1)

    def test_optional_failure_keeps_specialist_without_live_tools(self):
        chat, runtime = self.make_chat(optional=True, error=True,
            rejected=[{"field":"accommodation_preferences", "reason":"ungrounded_quote"}])
        result = chat.ask("Compare hotels and remember my parking preference")
        self.assertEqual(result.actions, ["hotel"])
        self.assertTrue(result.routing["context_optional_fallback"])
        self.assertEqual(runtime.general, 1)
        self.assertEqual(runtime.live, 0)
        self.assertEqual(chat.state.context, confirmed())

    def test_material_partial_failure_blocks_specialist_and_rolls_back(self):
        chat, runtime = self.make_chat(updates=[ContextUpdate(field="adults",values=["3"],quote="3 adults")],
            rejected=[{"field":"start_date","reason":"ungrounded_quote"}])
        result = chat.ask("Change to 3 adults and new dates; compare hotels")
        self.assertFalse(result.actions)
        self.assertTrue(result.routing["context_extraction_failed"])
        self.assertEqual(chat.state.context, confirmed())
        self.assertEqual(runtime.live + runtime.general, 0)

    def test_failed_required_extraction_blocks_lookup(self):
        chat, runtime = self.make_chat(error=True)
        result = chat.ask("Change the dates and compare hotels")
        self.assertFalse(result.actions)
        self.assertEqual(runtime.general + runtime.live, 0)

    def test_empty_required_delta_does_not_authorize_paid_lookup(self):
        chat, runtime = self.make_chat()
        result = chat.ask("Change the dates and compare hotels")
        self.assertFalse(result.actions)
        self.assertEqual(runtime.general + runtime.live, 0)
