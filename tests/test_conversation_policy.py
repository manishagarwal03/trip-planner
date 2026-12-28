"""Regression fixtures from the v3 provider logs. No LLM or CrewAI dependency."""
from datetime import date
import unittest

from trip_planner.models.conversation import (
    Capability, ContextUpdate, ConversationState, DiscoveryOption, PendingAction,
    RouterDecision, RouterInput, TripContext,
)
from trip_planner.models.hotel import HotelResearchReport, HotelOption
from trip_planner.models.plan import ItineraryReport, ItineraryDay
from trip_planner.models.transportation import TransportationReport, RegionalJourney
from trip_planner.models.visa import VisaResearchReport, EntryRequirement
from trip_planner.models.research import ResearchBudget
from trip_planner.models.discovery import DiscoveryReport
from trip_planner.services.conversation import (
    apply_context, resolve_route, supporting_findings, validate_discovery, render_report,
)
from trip_planner.services.conversation_policy import prepare_decision, excluded_keys
from trip_planner.services.research import ResearchSession

TODAY = date(2026, 12, 27)


def update(field, values, quote, clear=False):
    return ContextUpdate(field=field, values=values, quote=quote, clear=clear)


def turn(state, text, **kwargs):
    return prepare_decision(state, RouterDecision(**kwargs), text, TODAY)


def candidate():
    return DiscoveryOption(city_or_region="Tbilisi & Greater Caucasus",
                           country="Georgia", rationale="Mountains")


def populated():
    return ConversationState(
        context=TripContext(origin="Dubai", destination="Georgia", destination_country="Georgia",
                            duration_days=5),
        discoveries=[candidate()],
        reports={
            "transport": TransportationReport(regional_journeys=[
                RegionalJourney(origin="Tbilisi", destination="Kazbegi",
                                recommended_mode="self_drive", estimated_distance_km=152)]),
            "hotel": HotelResearchReport(hotels=[
                HotelOption(name="Example Hotel", location="Tbilisi", rationale="Family base")]),
            "visa": VisaResearchReport(entry_requirements=[
                EntryRequirement(destination_country="Georgia", passport_nationality="India")]),
            "itinerary": ItineraryReport(days=[ItineraryDay(day=1, title="Arrival")]),
        })


class PolicyTests(unittest.TestCase):
    def test_gemini_placeholder_and_premature_discovery_regression(self):
        state = ConversationState()
        decision, _, diag = turn(state, "I want to plan a five-day family vacation from Dubai.",
            updates=[
                update("duration_days", ["5"], "five-day"),
                update("travel_style", ["family"], "family"),
                update("origin", ["Dubai"], "from Dubai"),
                update("destination", ["null"], "family"),
                update("start_date", ["1970-01-01"], "five-day"),
                update("adults", ["1"], "family"),
                update("max_flight_hours", ["0.1"], "five-day"),
                update("total_budget", ["0", "USD"], "family"),
            ], actions=["discovery"], intent_quote="plan a five-day family vacation")
        self.assertEqual(decision.context.origin, "Dubai")
        self.assertEqual(decision.context.duration_days, 5)
        self.assertIsNone(decision.context.travellers)
        self.assertIsNone(decision.context.destination)
        self.assertIsNone(decision.context.start_date)
        self.assertIsNone(decision.context.constraints.total_budget)
        self.assertIsNone(decision.context.constraints.max_flight_hours)
        self.assertEqual(decision.actions, [])
        self.assertEqual(len(diag["rejected_updates"]), 5)

    def test_origin_missing_recovered_and_stale_question_replaced(self):
        dec, _, _ = turn(ConversationState(),
            "I want to plan a five-day family vacation from Dubai.",
            actions=["discovery"], intent_quote="family vacation",
            reply="Where are you travelling from?", follow_up_question="What is your origin?")
        self.assertEqual(dec.context.origin, "Dubai")
        self.assertEqual(dec.context.duration_days, 5)
        self.assertEqual(dec.context.preferences.travel_style, "family")
        self.assertFalse(dec.actions)
        self.assertNotIn("travelling from?", dec.reply)
        self.assertIn("destination", dec.follow_up_question)

    def test_latest_georgia_drive_overrides_old_discovery(self):
        state = ConversationState(discoveries=[candidate()])
        dec, _, diag = turn(state, "Georgia looks interesting. Can I drive to Kazbegi?",
                            actions=["discovery"], intent_quote="Georgia looks interesting")
        self.assertEqual(dec.actions, [Capability.TRANSPORT])
        self.assertEqual(dec.context.destination_country, "Georgia")
        self.assertEqual(dec.context.destination, "Tbilisi")
        self.assertTrue(diag["intent_guard_used"])
        self.assertEqual(resolve_route(dec)[0], [Capability.TRANSPORT])

    def test_latest_drive_without_previous_matching_candidate(self):
        dec, _, _ = turn(ConversationState(), "Georgia looks interesting. Can I drive to Kazbegi?",
                         actions=["discovery"], intent_quote="Georgia")
        self.assertEqual(dec.context.destination, "Georgia")
        self.assertEqual(dec.actions, [Capability.TRANSPORT])

    def test_hotel_request_overrides_discovery(self):
        state = populated()
        dec, _, _ = turn(state, "Suggest three family-friendly hotels in Tbilisi with parking.",
                         actions=["discovery"], intent_quote="Suggest")
        self.assertEqual(dec.actions, [Capability.HOTEL])
        self.assertEqual(state.context.destination, "Georgia")

    def test_existing_values_preserved_and_lists_appended(self):
        state = populated()
        state.context.preferences.preferred_activities = ["mountains"]
        dec, _, _ = turn(state, "We are two adults and a nine-year-old child. Our budget is AED 12,000. We also like nature.",
            updates=[update("adults", ["2"], "two adults"),
                     update("children_ages", ["9"], "nine-year-old child"),
                     update("total_budget", ["12000", "AED"], "budget is AED 12,000"),
                     update("preferred_activities", ["nature"], "also like nature")],
            actions=["discovery"], intent_quote="We are two adults")
        self.assertEqual(dec.context.origin, "Dubai")
        self.assertEqual(dec.context.travellers.adults, 2)
        self.assertEqual(dec.context.travellers.children_ages, [9])
        self.assertEqual(str(dec.context.constraints.total_budget.amount), "12000")
        self.assertEqual(dec.context.preferences.preferred_activities, ["mountains", "nature"])
        self.assertFalse(dec.actions)

    def test_stale_quote_cannot_modify_context_or_start_research(self):
        state = populated()
        dec, _, diag = turn(state, "Thanks!", updates=[update("origin", ["Paris"], "from Paris")],
                            actions=["discovery"], intent_quote="suggest destinations")
        self.assertEqual(dec.context.origin, "Dubai")
        self.assertFalse(dec.actions)
        self.assertEqual(len(diag["rejected_updates"]), 1)

    def test_gcc_excluded_even_if_concierge_omits_expansion(self):
        dec, _, _ = turn(ConversationState(context=TripContext(origin="Dubai")),
            "Suggest three destinations within four hours of nonstop flight, excluding GCC countries.",
            actions=["discovery"], intent_quote="Suggest three destinations",
            updates=[update("max_flight_hours", ["4"], "four hours")])
        self.assertEqual(len(excluded_keys(dec.context.constraints.excluded_countries)), 6)
        self.assertTrue(dec.context.constraints.direct_flights_only)
        report = DiscoveryReport(candidates=[DiscoveryOption(city_or_region="Muscat", country="Oman", rationale="Example"), candidate()])
        clean = validate_discovery(report, dec.context, ResearchSession("test", "test", ResearchBudget()))
        self.assertEqual([c.country for c in clean.candidates], ["Georgia"])

    def test_pending_visa_resumes_despite_stale_discovery(self):
        state = populated()
        dec, _, _ = turn(state, "Do we need a visa?", actions=["discovery"], intent_quote="visa")
        accepted, pending = resolve_route(dec, "Do we need a visa?")
        self.assertFalse(accepted)
        self.assertEqual(pending[0].required_field, "passport_nationalities")
        state.pending_actions = pending
        dec, resumed, _ = turn(state, "We have Indian passports and UAE Golden Visas.",
            actions=["discovery"], intent_quote="Indian passports",
            updates=[update("passport_nationalities", ["Indian"], "Indian passports"),
                     update("residence_country", ["UAE"], "UAE Golden Visas"),
                     update("residence_status", ["Golden Visas"], "UAE Golden Visas")])
        self.assertEqual(dec.actions, [Capability.VISA])
        self.assertEqual(resumed[0].request, "Do we need a visa?")
        self.assertEqual(resolve_route(dec)[0], [Capability.VISA])

    def test_pending_not_forced_when_subject_changes(self):
        state = populated()
        state.pending_actions = [PendingAction(action="visa", required_field="passport_nationalities",
                                  question="Nationality?", request="Do we need a visa?")]
        dec, resumed, _ = turn(state, "Find hotels in Tbilisi.", actions=["visa"], intent_quote="Find hotels")
        self.assertEqual(dec.actions, [Capability.HOTEL])
        self.assertFalse(resumed)

    def test_simple_numeric_pending_answer(self):
        state = populated()
        state.context.duration_days = None
        state.pending_actions = [PendingAction(action="itinerary", required_field="duration_days",
                                  question="How many days?", request="Create a plan")]
        dec, resumed, _ = turn(state, "5", updates=[update("duration_days", ["5"], "5")])
        self.assertEqual(dec.context.duration_days, 5)
        self.assertEqual(dec.actions, [Capability.ITINERARY])
        self.assertTrue(resumed)

    def test_residency_updates_only_invalidate_dependent_results(self):
        state = populated()
        ctx = state.context.model_copy(deep=True)
        ctx.passport_nationalities = ["Indian"]
        ctx.residence_country = "UAE"
        self.assertEqual(set(apply_context(state, ctx)), {"visa", "itinerary"})
        self.assertEqual(set(state.reports), {"transport", "hotel"})
        self.assertTrue(state.discoveries)
        self.assertTrue(supporting_findings(state, Capability.ITINERARY))

    def test_accommodation_updates_do_not_delete_transport(self):
        state = populated()
        ctx = state.context.model_copy(deep=True)
        ctx.accommodation_preferences = ["parking"]
        self.assertEqual(set(apply_context(state, ctx)), {"hotel", "itinerary"})
        self.assertIn("transport", state.reports)

    def test_country_change_invalidates_all_specialists(self):
        state = populated()
        ctx = state.context.model_copy(deep=True)
        ctx.destination = "Armenia"
        ctx.destination_country = "Armenia"
        self.assertEqual(set(apply_context(state, ctx)), {"transport", "hotel", "visa", "itinerary"})

    def test_country_to_known_route_city_preserves_transport_and_visa(self):
        state = populated()
        ctx = state.context.model_copy(deep=True)
        ctx.destination = "Tbilisi"
        self.assertEqual(set(apply_context(state, ctx)), {"hotel", "itinerary"})
        self.assertIn("transport", state.reports)
        self.assertIn("visa", state.reports)

    def test_explicit_clear_not_confused_with_unknown(self):
        state = populated()
        state.context.constraints.max_flight_hours = 4
        dec, _, _ = turn(state, "Remove the flight hour limit.",
                         updates=[update("max_flight_hours", [], "Remove the flight hour limit", True)])
        self.assertIsNone(dec.context.constraints.max_flight_hours)
        dec, _, _ = turn(state, "No idea.", updates=[update("max_flight_hours", [], "No idea", True)])
        self.assertEqual(dec.context.constraints.max_flight_hours, 4)

    def test_latest_message_separate_from_history_payload(self):
        router = RouterInput(context=TripContext(origin="Dubai"), recent_messages=[],
                             candidate_names=[], available_reports=[], message="Can I drive?",
                             current_date=TODAY)
        inputs = router.to_crew_inputs()
        self.assertEqual(inputs["latest_message"], "Can I drive?")
        self.assertNotIn("Can I drive?", inputs["routing_context"])
        self.assertIn("Dubai", inputs["confirmed_context"])

    def test_bare_candidate_selection_does_not_restart_discovery(self):
        dec, _, _ = turn(ConversationState(discoveries=[candidate()]), "Georgia",
                         actions=["discovery"], intent_quote="Georgia")
        self.assertFalse(dec.actions)
        self.assertEqual(dec.context.destination, "Tbilisi")

    def test_hotel_query_for_existing_route_preserves_trip_base(self):
        state = populated()
        dec, _, _ = turn(state, "Suggest hotels in Tbilisi.", actions=["hotel"],
                         intent_quote="Suggest hotels", updates=[update("destination", ["Tbilisi"], "Tbilisi")])
        self.assertEqual(dec.context.destination, "Georgia")
        self.assertEqual(dec.actions, [Capability.HOTEL])
        self.assertEqual(set(apply_context(state, dec.context)), {"hotel", "itinerary"})
        self.assertEqual(dec.context.base_city, "Tbilisi")
        self.assertIn("transport", state.reports)

    def test_route_question_does_not_research_residence_visa(self):
        dec, _, _ = turn(populated(), "Can I drive to Kazbegi with a UAE Golden Visa?",
                         actions=["discovery"], intent_quote="Can I drive")
        self.assertEqual(dec.actions, [Capability.TRANSPORT])

    def test_router_schema_does_not_contain_full_trip_context(self):
        schema = RouterDecision.model_json_schema()
        self.assertNotIn("context", schema["properties"])
        self.assertIn("updates", schema["properties"])


if __name__ == "__main__":
    unittest.main()