"""Offline v3.2 regression replay. Provider outputs are fixtures, not API calls."""
from datetime import date
import unittest

from trip_planner.models.conversation import (
    Capability, ContextUpdate, ConversationState, DiscoveryOption, RouterDecision, RouterInput,
    Message, TripContext,
)
from trip_planner.models.hotel import HotelResearchReport, HotelOption
from trip_planner.models.plan import ItineraryReport, ItineraryDay
from trip_planner.models.transportation import TransportationReport, RegionalJourney
from trip_planner.models.visa import VisaResearchReport, EntryRequirement
from trip_planner.models.research import ResearchBudget
from trip_planner.services.conversation import (
    apply_context, resolve_route, supporting_findings, validate_report, render_report,
)
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.research import ResearchSession

TODAY = date(2026, 12, 27)


def update(field, values, quote):
    return ContextUpdate(field=field, values=values, quote=quote)


def advance(state, message, proposed):
    decision, resumed, diag = prepare_decision(state, proposed, message, TODAY)
    removed = apply_context(state, decision.context)
    actions, pending = resolve_route(decision, message)
    if decision.actions:
        state.pending_actions = pending
    return actions, removed


def session():
    return ResearchSession("test", "Georgia", ResearchBudget())


def maps(s, origin="Tbilisi, Georgia", destination="Stepantsminda (Kazbegi), Georgia"):
    return s.record("maps", {
        "status": "ok", "provider": "google_maps", "retrieved_at": "fixture",
        "origin": origin, "destination": destination, "travel_mode": "DRIVE",
        "distance_meters": 152000, "duration_seconds": 10766,
        "attribution": "Google Maps",
    })["evidence_id"]


def extract(s, url):
    payload = {"status": "ok", "provider": "tavily", "retrieved_at": "fixture",
               "results": [{"url": url, "content": "Synthetic test fixture"}]}
    s.record("search", payload)
    return s.record("extract", payload)["results"][0]["evidence_id"]


def entry(ref, **kwargs):
    return EntryRequirement(destination_country="Georgia", passport_nationality="Indian",
                            evidence_ids=[ref], **kwargs)


class V32Tests(unittest.TestCase):
    def test_nine_turn_replay_with_missing_and_wrong_provider_updates(self):
        for provider in ("openai", "gemini"):
            with self.subTest(provider=provider):
                state = ConversationState()
                turns = [
                    ("Hi, how are you?", RouterDecision(), []),
                    ("I want to plan a five-day family vacation from Dubai.", RouterDecision(), []),
                    ("We are two adults and a nine-year-old child, with a budget of AED 12,000.",
                     RouterDecision(updates=[update("children_count", ["1"], "a nine-year-old child")]), []),
                    ("Suggest three destinations within four hours of nonstop flight, excluding GCC countries.",
                     RouterDecision(actions=["discovery"], intent_quote="Suggest three destinations"), [Capability.DISCOVERY]),
                    ("Georgia looks interesting. Can I drive to Kazbegi?",
                     RouterDecision(updates=[update("destination", ["Kazbegi" if provider == "openai" else "Georgia"],
                                                    "Kazbegi" if provider == "openai" else "Georgia")]), [Capability.TRANSPORT]),
                    ("Suggest three family-friendly hotels in Tbilisi with parking and vegetarian breakfast.",
                     RouterDecision(updates=[update("destination", ["Tbilisi"], "Tbilisi")] if provider == "openai" else []), [Capability.HOTEL]),
                    ("Do we need a visa?", RouterDecision(), []),
                    ("We have Indian passports and UAE Golden Visas.",
                     RouterDecision(updates=[update("passport_nationalities", ["Indian"], "Indian passports")]), [Capability.VISA]),
                    ("Create a relaxed five-day itinerary.", RouterDecision(), [Capability.ITINERARY]),
                ]
                for index, (message, reply, expected) in enumerate(turns):
                    acts, removed = advance(state, message, reply)
                    self.assertEqual(acts, expected, message)
                    if index == 3:
                        # OpenAI did not include Georgia; Gemini did.
                        state.discoveries = [DiscoveryOption(
                            city_or_region="Cairo" if provider == "openai" else "Tbilisi",
                            country="Egypt" if provider == "openai" else "Georgia", rationale="Fixture")]
                        self.assertFalse(state.pending_actions)
                    if index == 4:
                        state.reports["transport"] = TransportationReport(regional_journeys=[
                            RegionalJourney(origin="Tbilisi", destination="Kazbegi", recommended_mode="self_drive")])
                    if index == 5:
                        self.assertIn("transport", state.reports)
                        state.reports["hotel"] = HotelResearchReport(hotels=[
                            HotelOption(name="Fixture", location="Tbilisi", rationale="Family base")])
                    if index == 6:
                        self.assertEqual(state.pending_actions[0].required_field, "passport_nationalities")
                    if index == 7:
                        state.reports["visa"] = VisaResearchReport()
                    if index == 8:
                        self.assertTrue(any("Kazbegi" in f.title for f in supporting_findings(state, Capability.ITINERARY)))
                        state.reports["itinerary"] = ItineraryReport(days=[ItineraryDay(day=1, title="Arrival")])
                c = state.context
                self.assertEqual(c.origin, "Dubai")
                self.assertEqual(c.destination_country, "Georgia")
                self.assertEqual(c.base_city, "Tbilisi")
                self.assertIn("Kazbegi", c.places_of_interest)
                self.assertEqual(c.travellers.model_dump(), {"adults": 2, "children_count": 1, "children_ages": [9]})
                self.assertEqual(c.constraints.max_flight_hours, 4)
                self.assertTrue(c.constraints.direct_flights_only)
                self.assertEqual(str(c.constraints.total_budget.amount), "12000")
                self.assertEqual(len(c.constraints.excluded_countries), 6)
                self.assertEqual(c.residence_country, "United Arab Emirates")
                self.assertEqual(c.residence_status, "UAE Golden Visa")
                self.assertIn("vegetarian breakfast", c.accommodation_preferences)
                self.assertEqual(c.itinerary_pace, "relaxed")
                self.assertEqual(c.preferences.travel_style, "family")
                self.assertEqual(set(state.reports), {"transport", "hotel", "visa", "itinerary"})

    def test_no_headcount_inferred_from_family_or_ambiguous_children(self):
        for message in ("We are a family.", "We are two adults or three adults.",
                        "We have a nine-year-old child and a five-year-old child."):
            state = ConversationState()
            advance(state, message, RouterDecision())
            self.assertIsNone(state.context.travellers)

    def test_discovery_flight_constraint_does_not_add_transport(self):
        state = ConversationState(context=TripContext(origin="Dubai"))
        actions, _ = advance(state, "Suggest destinations within four hours of nonstop flight.", RouterDecision())
        self.assertEqual(actions, [Capability.DISCOVERY])
        self.assertFalse(state.pending_actions)

    def test_actual_destination_switch_clears_local_scope_and_reports(self):
        state = ConversationState(context=TripContext(destination="Georgia", destination_country="Georgia",
            base_city="Tbilisi", places_of_interest=["Kazbegi"]), reports={"transport": TransportationReport()})
        advance(state, "Switch to Armenia instead.", RouterDecision(updates=[update("destination", ["Armenia"], "Armenia")]))
        self.assertEqual(state.context.destination_country, "Armenia")
        self.assertIsNone(state.context.base_city)
        self.assertFalse(state.context.places_of_interest)
        self.assertFalse(state.reports)

    def test_maps_metrics_use_actual_route_values_not_model_estimates(self):
        s = session()
        ref = maps(s)
        report = TransportationReport(regional_journeys=[RegionalJourney(origin="Tbilisi",
            destination="Kazbegi", recommended_mode="self_drive", evidence_ids=[ref],
            estimated_distance_km=100, estimated_duration_hours=2)])
        validate_report(report, s)
        self.assertEqual(report.regional_journeys[0].estimated_distance_km, 152)
        self.assertAlmostEqual(report.regional_journeys[0].estimated_duration_hours, 10766/3600)

    def test_unrelated_or_missing_maps_cannot_support_estimate(self):
        s = session()
        ref = maps(s, origin="Paris, France", destination="Lyon, France")
        report = TransportationReport(regional_journeys=[RegionalJourney(origin="Tbilisi",
            destination="Kazbegi", recommended_mode="self_drive", evidence_ids=[ref],
            estimated_distance_km=100, estimated_duration_hours=2)])
        validate_report(report, s)
        self.assertIsNone(report.regional_journeys[0].estimated_distance_km)
        self.assertIsNone(report.regional_journeys[0].estimated_duration_hours)
        self.assertIn("No matching Maps", render_report(Capability.TRANSPORT, report))

    def test_blog_or_spoofed_government_host_not_sufficient_for_visa(self):
        for url in ("https://travel.example.com/visas", "https://gov.ge.example.com/visas"):
            s = session()
            report = VisaResearchReport(entry_requirements=[entry(extract(s, url), status="visa_free")])
            validate_report(report, s)
            self.assertFalse(report.entry_requirements)
            self.assertIn("eligibility remains unresolved", render_report(Capability.VISA, report))

    def test_contradictory_visa_status_is_not_returned_as_required(self):
        s = session()
        ref = extract(s, "https://uae.mfa.gov.ge/en/visa-information")
        report = VisaResearchReport(entry_requirements=[entry(ref, status="visa_required",
            conditions=["Holders of a qualifying permit may enter visa-free if valid."])])
        validate_report(report, s)
        self.assertEqual(report.entry_requirements[0].status, "conditional_exemption")

    def test_unknown_visa_conflict_stays_unresolved(self):
        s = session()
        ref = extract(s, "https://uae.mfa.gov.ge/fixture")
        report = VisaResearchReport(entry_requirements=[entry(ref, status="visa_required"),
                                                        entry(ref, status="visa_free")])
        validate_report(report, s)
        self.assertTrue(all(e.status == "unresolved" for e in report.entry_requirements))

    def test_compact_router_payload_omits_empty_default_fields(self):
        task = RouterInput(context=TripContext(origin="Dubai"), recent_messages=[],
            candidate_names=[], available_reports=[], message="Hi", current_date=TODAY)
        self.assertNotIn("places_of_interest", task.to_crew_inputs()["routing_context"])
        self.assertIn("Dubai", task.to_crew_inputs()["confirmed_context"])

    def test_hotel_renderer_focuses_on_named_properties(self):
        from trip_planner.models.specialist import Finding
        report = HotelResearchReport(hotels=[HotelOption(name="Fixture", location="Tbilisi", rationale="Family base")],
                                     recommended_areas=[Finding(title="Unrequested area", detail="Other")])
        reply = render_report(Capability.HOTEL, report)
        self.assertIn("Fixture", reply)
        self.assertNotIn("Unrequested area", reply)


if __name__ == "__main__":
    unittest.main()