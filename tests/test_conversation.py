"""Phase 4B.2: offline presentation, retained-result policy and Flow contract."""
import importlib.util
import unittest
from datetime import date

from trip_planner.models.conversation import (
    Capability, ConversationState, TripContext, RouterDecision, CombinedTurnDecision,
    ConversationProposal, ContextUpdate,
)
from trip_planner.models.discovery import DiscoveryOption, DiscoveryReport
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.models.specialist import Finding
from trip_planner.models.transportation import TransportationReport
from trip_planner.models.research import ResearchEvidence
from trip_planner.services.conversation_presentation import (
    SourceFootnotes, candidate_summaries, compact_discovery,
    compact_report, retained_response, setup_acknowledgement,
)
from trip_planner.services.structured_output import normalize_research_proposal
from scripts.routing_diagnostics import safe_routing


def fixture():
    evidence = ResearchEvidence(evidence_id="internal:secret-123", stage="chat_discovery",
        scope="candidate", kind="search", provider="tavily", retrieved_at="fixture",
        url="https://example.com/georgia", title="Destination guide")
    options = [
        DiscoveryOption(city_or_region="Tbilisi", country="Georgia",
            rationale="Mountain scenery and family nature walks.",
            relevant_experiences=["Mountain trails"], evidence_ids=[evidence.evidence_id]),
        DiscoveryOption(city_or_region="Yerevan", country="Armenia", rationale="Lake and cultural trips."),
        DiscoveryOption(city_or_region="Baku", country="Azerbaijan", rationale="Coastal parks."),
    ]
    return ConversationState(context=TripContext(origin="Dubai", duration_days=5,
        constraints={"max_flight_hours": 4, "direct_flights_only": True}),
        discoveries=options, evidence=[evidence])


def proposal(view="recommend_one", choice="Tbilisi, Georgia"):
    return RouterDecision(actions=["discovery"], execution_type="specialist",
        intent_quote="Which is best?", retained_view=view, selected_candidate=choice,
        compare_previous_candidates=True)


class PresentationTests(unittest.TestCase):
    def setUp(self):
        self.state = fixture()
        self.refs = SourceFootnotes()
        self.refs.add_evidence(self.state.evidence)

    def retained(self, p=None, prior=None, routing=None):
        return retained_response(p or proposal(), self.state,
            prior or self.state.context.model_copy(deep=True), routing or {}, self.refs)

    def test_single_recommendation_uses_retained_candidate_only(self):
        before = self.state.model_dump()
        text, reused = self.retained()
        self.assertTrue(reused)
        self.assertIn("Tbilisi, Georgia", text)
        self.assertIn("Mountain scenery", text)
        self.assertNotIn("Yerevan", text)
        self.assertNotIn("Baku", text)
        self.assertIn("flight duration in both directions", text)
        self.assertIn("nonstop connectivity", text)
        self.assertIn("[1]", text)
        self.assertNotIn("internal:", text + self.refs.footer())
        self.assertIn("https://example.com/georgia", self.refs.footer())
        self.assertEqual(before, self.state.model_dump())

    def test_compare_keeps_all_without_fabricated_ranking(self):
        text, reused = self.retained(proposal("compare", ""))
        self.assertTrue(reused)
        for city in ("Tbilisi", "Yerevan", "Baku"):
            self.assertIn(city, text)
        self.assertNotIn("Best provisional fit", text)

    def test_unknown_choice_not_fresh_research(self):
        text, reused = self.retained(proposal(choice="Istanbul, Turkey"))
        self.assertFalse(reused)
        self.assertNotIn("Istanbul", text)
        self.assertIn("retained shortlist", text)

    def test_changed_context_cannot_reuse(self):
        self.assertFalse(self.retained(prior=TripContext(origin="Mumbai"))[1])
        self.assertFalse(self.retained(routing={"applied_fields":["max_flight_hours"]})[1])

    def test_known_violation_cannot_be_selected(self):
        self.state.discoveries[0].estimated_max_flight_hours = 5
        self.assertFalse(self.retained()[1])

    def test_excluded_country_cannot_be_selected(self):
        self.state.context.constraints.excluded_countries = ["Georgia"]
        self.assertFalse(self.retained()[1])

    def test_recap_not_a_new_lookup(self):
        self.state.reports["transport"] = TransportationReport(
            findings=[Finding(title="Private driver", detail="Consider for mountain roads.")])
        p = RouterDecision(actions=["transport"], execution_type="specialist", retained_view="recap")
        reply, reused = self.retained(p)
        self.assertTrue(reused)
        self.assertIn("not a fresh lookup", reply)
        self.assertIn("Private driver", reply)
        self.assertFalse(self.retained(p.model_copy(update={"actions":[Capability.VISA]}))[1])

    def test_bounded_candidate_summaries(self):
        rows = candidate_summaries(self.state.discoveries * 4)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["name"], "Tbilisi, Georgia")
        self.assertNotIn("internal:", str(rows))
        self.assertNotIn("https://", str(rows))

    def test_footnotes_dedup_and_preserve_unverified_status(self):
        self.assertEqual(self.refs.cite(["invented"]), " (unverified)")
        self.assertEqual(self.refs.cite(["internal:secret-123"] * 2), " [1]")
        self.assertEqual(self.refs.footer().count("https://example.com/georgia"), 1)

    def test_hotel_keeps_unknowns_and_relevant_amenities(self):
        report = HotelResearchReport(hotels=[HotelOption(name="Example", location="Old Town",
            rationale="Central family base.", parking_available=True, amenities=["Lift"])])
        text = compact_report(Capability.HOTEL, report, self.refs)
        self.assertIn("Parking: indicated", text)
        self.assertIn("Vegetarian breakfast: not verified", text)
        self.assertIn("Lift", text)
        self.assertIn("availability", text)

    def test_itinerary_keeps_days_and_safety_notes(self):
        report = ItineraryReport(days=[ItineraryDay(day=1, title="Arrival",
            activities=["Check in"], considerations=["Check road conditions"]),
            ItineraryDay(day=2, title="Mountains", activities=["Nature walk"])],
            limitations=["No live flight lookup."])
        text = compact_report(Capability.ITINERARY, report, self.refs)
        for part in ("Day 1", "Day 2", "Check road conditions", "No live flight lookup", "flexible"):
            self.assertIn(part, text)

    def test_setup_asks_missing_fact_not_origin_again(self):
        reply, question = setup_acknowledgement(self.state.context, ["origin", "duration_days"])
        self.assertIn("Dubai", reply)
        self.assertIn("5-day", reply)
        self.assertEqual(question, "Who will be travelling with you?")

    def test_wire_retained_selection_marks_comparison(self):
        wire = ConversationProposal(actions=["discovery"], execution_type="specialist",
            retained_view="recommend_one", selected_candidate="Tbilisi, Georgia")
        normalized = normalize_research_proposal(wire, self.state.context)
        self.assertTrue(normalized.compare_previous_candidates)
        self.assertEqual(normalized.selected_candidate, "Tbilisi, Georgia")
        self.assertEqual(normalize_research_proposal(
            wire.model_copy(update={"actions":[Capability.HOTEL]}), self.state.context).retained_view, "")

    def test_diagnostics_keep_reuse_flag(self):
        self.assertEqual(safe_routing({"retained_view":"recommend_one","research_reused":True,
                                     "private":"hidden"}),
                         {"retained_view":"recommend_one","research_reused":True})


@unittest.skipUnless(importlib.util.find_spec("crewai"), "CrewAI not installed")
class FlowTests(unittest.TestCase):
    def test_recommendation_does_not_call_specialist(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, task_input):
                assert len(task_input.candidate_summaries) == 3
                return CombinedTurnDecision(actions=["discovery"], execution_type="specialist",
                    intent_quote="Which is best?", retained_view="recommend_one",
                    selected_candidate="Tbilisi, Georgia", compare_previous_candidates=True,
                    context_extraction_required=False), {"stage":"understand_turn"}
            def research(self, *args):
                raise AssertionError("No new research should occur")
        chat = TripConversation(Runtime(), current_date=date(2026,12,29))
        chat.state = fixture()
        result = chat.ask("Which is best?")
        self.assertTrue(result.routing["research_reused"])
        self.assertIn("Tbilisi, Georgia", result.reply)
        self.assertNotIn("Yerevan", result.reply)
        self.assertEqual(len(chat.state.discoveries), 3)
        self.assertEqual(result.metrics[1]["research_attempts"], 0)

    def test_transport_followups_merge_unchanged_context(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.services.research import ResearchSession
        from trip_planner.models.research import ResearchBudget
        class Runtime:
            def interpret(self, task_input):
                return CombinedTurnDecision(actions=["transport"], execution_type="specialist",
                    context_extraction_required=False, intent_quote=task_input.message), {"stage":"understand_turn"}
            def research(self, action, task_input):
                assert action == Capability.TRANSPORT
                session = ResearchSession("chat_transport", "test", ResearchBudget())
                return TransportationReport(findings=[Finding(title=task_input.message,
                    detail="Provisional transport guidance.")]), session, {"stage":"chat_transport"}
        chat = TripConversation(Runtime(), current_date=date(2026,12,29))
        chat.state.context = TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia")
        chat.ask("Local transport options?")
        result = chat.ask("Road restrictions?")
        self.assertEqual(result.actions, [Capability.TRANSPORT])
        self.assertIn("Road restrictions?", result.reply)
        self.assertNotIn("Local transport options?", result.reply)
        titles = {f.title for f in chat.state.reports["transport"].findings}
        self.assertEqual(titles, {"Local transport options?", "Road restrictions?"})

    def test_setup_no_specialist(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, task_input):
                return CombinedTurnDecision(execution_type="direct_reply",
                    context_extraction_required=True, material_context_change=True,
                    intent_quote=task_input.message,
                    updates=[ContextUpdate(field="origin", values=["Dubai"], quote="Dubai"),
                             ContextUpdate(field="duration_days", values=["5"], quote="five-day")],
                    reply="Not confirmed yet."), {"stage":"understand_turn"}
            def research(self, *args):
                raise AssertionError("Setup should not call a specialist")
        chat = TripConversation(Runtime(), current_date=date(2026,12,29))
        result = chat.ask("I want to plan a five-day family vacation from Dubai.")
        self.assertEqual(result.actions, [])
        self.assertEqual(chat.state.context.origin, "Dubai")
        self.assertIn("Who will be travelling", result.reply)


if __name__ == "__main__":
    unittest.main()