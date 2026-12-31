"""Offline checks for the bounded MVP presentation hotfix."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from trip_planner.models.conversation import CombinedTurnDecision, TripContext
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.services.conversation_presentation import retained_hotel_transport_fallback
from trip_planner.services.response_synthesis import synthesis_token_budget


QUESTION = "Of those hotels, which is most convenient for public transport? Only compare the hotels already listed."


def hotel_report():
    return HotelResearchReport(hotels=[
        HotelOption(name="Hotel A", location="Central district", rationale="A quiet base.",
                    amenities=["Metro station nearby", "Pool", "No lift"],
                    limitations=["Walking time is not verified."], parking_available=False),
        HotelOption(name="Hotel B", location="Old Town", rationale="Traditional architecture.",
                    limitations=["No step-free access confirmed."]),
    ], limitations=["No date-specific availability confirmed."])


class HotfixTests(TestCase):
    def test_output_budget_respects_smaller_explicit_limit(self):
        for configured, expected in ((None, 6144), (8192, 6144), (3072, 3072), (1024, 1024)):
            with self.subTest(configured=configured):
                self.assertEqual(synthesis_token_budget(configured), expected)

    def test_focused_fallback_preserves_hotel_limitations_and_status(self):
        report = hotel_report()
        before = report.model_dump()
        ctx = TripContext(accommodation_preferences=["parking"])
        text = retained_hotel_transport_fallback(report, ctx, QUESTION)
        for expected in ("Hotel A", "Hotel B", "Metro station nearby",
                         "Walking time is not verified.", "No step-free access confirmed.",
                         "No date-specific availability confirmed.", "No lift",
                         "Parking: not indicated", "Parking: not verified",
                         "No specific public-transport access was recorded.",
                         "not a fresh lookup", "cannot establish a verified ranking"):
            self.assertIn(expected, text)
        self.assertNotIn("Pool", text)
        self.assertEqual(report.model_dump(), before)

    def test_general_and_multi_criteria_questions_keep_existing_renderer(self):
        for message in ("Compare these hotels", "Which hotel has the best pool?",
                        "Which hotel is most convenient for public transport and breakfast?"):
            self.assertIsNone(retained_hotel_transport_fallback(hotel_report(), TripContext(), message))


@skipUnless(find_spec("crewai"), "CrewAI not installed")
class FlowHotfixTests(TestCase):
    def test_retained_hotel_fallback_does_not_rerun_research(self):
        from trip_planner.flows.conversation import TripConversation

        class Runtime:
            def __init__(self):
                self.requests = []

            def interpret(self, task_input):
                return CombinedTurnDecision(
                    execution_type="specialist", actions=["hotel"],
                    intent_quote=task_input.message, retained_view="recap",
                    context_extraction_required=False,
                ), {"stage": "understand_turn"}

            def research(self, *args):
                raise AssertionError("Retained recap must not perform research")

            def synthesize(self, request):
                self.requests.append(request)
                return None, {"stage": "chat_synthesis", "synthesis_status": "fallback",
                              "synthesis_reason": "invalid_response", "synthesis_attempts": 1}

        runtime = Runtime()
        chat = TripConversation(runtime, current_date=date(2026, 12, 31))
        chat.state.context = TripContext(destination="Rome")
        chat.state.reports["hotel"] = hotel_report()
        result = chat.ask(QUESTION)
        self.assertEqual(len(runtime.requests), 1)
        self.assertIn("Pool", runtime.requests[0].grounded_draft)
        self.assertTrue(result.routing["research_reused"])
        self.assertEqual(result.routing["synthesis_status"], "fallback")
        self.assertIn("cannot establish a verified ranking", result.reply)
        self.assertIn("Metro station nearby", result.reply)
        self.assertNotIn("Pool", result.reply)