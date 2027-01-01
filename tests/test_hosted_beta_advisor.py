"""Phase 5D.3: offline advisor presentation regressions; no provider calls."""
from datetime import date
from importlib.util import find_spec
import json
from unittest import TestCase, skipUnless

from trip_planner.models.conversation import Capability, Message, TripContext, ConversationState, RouterDecision
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.services.conversation_policy import context_clarification
from trip_planner.services.conversation_presentation import (
    SourceFootnotes, compact_report, protect_itinerary_budget, setup_acknowledgement,
)
from trip_planner.services.response_synthesis import (
    advisor_question, optional_follow_up_allowed, report_anchors, safe_request,
    strip_citations, synthesize_once, validate_response, SynthesisRequest,
)
from scripts.benchmark_agent_tools import safe_metric
from scripts.routing_diagnostics import safe_routing
from trip_planner.evaluation.runner import safe_metrics, safe_routing as evaluation_routing


class AdvisorPresentationTests(TestCase):
    def test_initial_setup_is_a_sentence_and_asks_missing_fact(self):
        ctx = TripContext(origin="Bengaluru", travel_scope="domestic", duration_days=5)
        reply, question = setup_acknowledgement(ctx, ["origin", "duration_days", "travel_scope"])
        self.assertEqual(reply, "Let's plan a 5-day domestic trip from Bengaluru.")
        self.assertEqual(question, "Who will be travelling with you?")

    def test_validated_family_and_budget_are_acknowledged(self):
        ctx = TripContext(origin="Bengaluru", duration_days=5,
            travellers={"adults": 2, "children_count": 1, "children_ages": [9]},
            constraints={"total_budget": {"amount": "60000", "currency": "INR"}},
            preferences={"preferred_activities": ["nature", "wildlife"], "dietary_preferences": ["vegetarian"]})
        reply, question = setup_acknowledgement(ctx, ["adults", "children_count", "children_ages",
            "total_budget", "preferred_activities", "dietary_preferences"])
        for value in ("2 adults and 1 child (age 9)", "INR 60,000", "nature", "wildlife", "vegetarian"):
            self.assertIn(value, reply)
        self.assertNotIn("interests:", reply)
        self.assertNotIn("budget", question.lower())

    def test_correction_never_volunteers_another_question(self):
        ctx = TripContext(origin="Dubai", destination="Amman", duration_days=4)
        reply, question = setup_acknowledgement(ctx, ["duration_days"],
            prior=ctx.model_copy(update={"duration_days": 5}), message="Just change the duration to four days")
        self.assertIn("4-day", reply)
        self.assertIsNone(question)

    def test_unknown_child_age_not_invented(self):
        ctx = TripContext(travellers={"adults": 2, "children_count": 1})
        reply, _ = setup_acknowledgement(ctx, ["adults", "children_count"])
        self.assertIn("2 adults and 1 child", reply)
        self.assertNotIn("age", reply)

    def test_no_internal_field_name_in_clarification(self):
        self.assertEqual(context_clarification([{"field": "duration_days", "reason": "ValueError"}]),
                         "Could you confirm your trip duration?")

    def test_road_plan_uses_mode_neutral_travel_and_cost(self):
        ctx = TripContext(origin="Bengaluru", destination="Chikkamagaluru", travel_scope="domestic",
            mobility_preferences=["our own car"], duration_days=4,
            constraints={"total_budget": {"amount": "45000", "currency": "INR"}})
        report = ItineraryReport(days=[ItineraryDay(day=1, title="Arrival",
            activities=["Drive to the resort"], considerations=["Check road conditions."])])
        decorated = protect_itinerary_budget(report, ctx)
        text = compact_report(Capability.ITINERARY, decorated, SourceFootnotes(), context=ctx)
        self.assertNotIn("flight", text.casefold())
        self.assertIn("INR 45,000", text)
        self.assertIn("Check road conditions.", text)
        self.assertIn("flexible until travel timings are confirmed", text)
        _, anchors = report_anchors(decorated)
        self.assertIn("Keep arrival and departure activities flexible until travel timings are confirmed.", anchors)
        self.assertEqual(report.limitations, [])

    def test_generated_evidence_ids_not_displayed(self):
        self.assertEqual(strip_citations("Drive via NH75 [a1b2c3d4e5f6-1, b1b2c3d4e5f6-2] [1]."),
                         "Drive via NH75.")
        self.assertEqual(strip_citations("Route NH75, 4.5 hours."), "Route NH75, 4.5 hours.")
        self.assertNotIn("a1b2c3d4e5f6-1", strip_citations("Check access a1b2c3d4e5f6-1."))

    def test_final_plan_suppresses_optional_offer(self):
        message = "Give me a concise final trip plan that I can share with my wife."
        self.assertFalse(optional_follow_up_allowed(message))
        self.assertEqual(advisor_question("Would you like hotel options?", message), "")
        r = safe_request(ConversationState(), message, "Stay at a coffee estate.")
        self.assertFalse(r.optional_follow_up_allowed)
        answer, question = validate_response(json.dumps({
            "answer": "Stay at a coffee estate.\n\n**Bottom line:** Choose the estate stay."
                      "\n\nWould you like hotel options?",
            "follow_up_question": "Would you like hotel options?"}), r)
        self.assertTrue(answer.endswith("Choose the estate stay."))
        self.assertEqual(question, "")

    def test_question_is_useful_and_not_repeated(self):
        history = [Message(role="assistant", text="Nice choice! Would you like a safari?")]
        self.assertEqual(advisor_question("Would you like a safari?", "Tell me about resorts", history), "")
        self.assertEqual(advisor_question("Anything else?", "Tell me about resorts"), "")
        self.assertEqual(advisor_question("Would you like a resort with a pool?", "Tell me about resorts", history),
                         "Would you like a resort with a pool?")

    def test_takeaway_subject_to_existing_grounding_guards(self):
        req = SynthesisRequest("Choose one", {}, [],
            "Tbilisi, Georgia. Availability not confirmed. [1]",
            required_labels=["Tbilisi, Georgia"], required_text=["Availability not confirmed."],
            forbidden_labels=["Yerevan"])
        good = "**Tbilisi, Georgia** is my provisional pick. Availability not confirmed.\n\n**Bottom line:** Check availability before booking."
        self.assertEqual(validate_response(json.dumps({"answer": good}), req)[0], good)
        with self.assertRaisesRegex(ValueError, "new_numeric_claim"):
            validate_response(json.dumps({"answer": good + " It costs 50 AED."}), req)
        with self.assertRaisesRegex(ValueError, "missing_qualification"):
            validate_response(json.dumps({"answer": "Tbilisi, Georgia. **Bottom line:** Book it."}), req)
        with self.assertRaisesRegex(ValueError, "unexpected_alternative"):
            validate_response(json.dumps({"answer": good + " Or choose Yerevan."}), req)

    def test_synthesis_uses_single_existing_call_and_no_history_leak(self):
        class Stub:
            count = 0
            def call(self, *, messages):
                self.count += 1
                self.messages = messages
                return json.dumps({"answer": "Stay in the city.\n\n**Bottom line:** Keep the city base."})
            def get_token_usage_summary(self):
                return {"successful_requests": 1}
        state = ConversationState(history=[Message(role="assistant", text="PRIVATE LIVE CONTENT")])
        req = safe_request(state, "Where should I stay?", "Stay in the city.")
        llm = Stub()
        result, metric = synthesize_once(req, lambda: llm)
        self.assertEqual(llm.count, 1)
        self.assertEqual(metric["synthesis_status"], "applied")
        self.assertIn("Bottom line:", llm.messages[0]["content"])
        self.assertNotIn("PRIVATE LIVE CONTENT", llm.messages[1]["content"])
        self.assertIn("Bottom line:", result[0])

    def test_scope_diagnostics_are_exported_without_raw_content(self):
        routing = {"research_scope": "hotel_compare", "private": "not allowed"}
        metric = {"stage": "chat_hotel", "research_scope": "hotel_compare", "retained_report_preserved": True}
        self.assertEqual(safe_routing(routing), {"research_scope": "hotel_compare"})
        self.assertEqual(evaluation_routing(routing), {"research_scope": "hotel_compare"})
        self.assertEqual(safe_metric(metric), metric)
        self.assertEqual(safe_metrics([metric]), [metric])
        self.assertEqual(safe_routing({"research_scope": "random user content"}), {})


@skipUnless(find_spec("crewai"), "CrewAI unavailable")
class AdvisorFlowTests(TestCase):
    def test_greeting_uses_no_llm_or_specialist(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, *a):
                raise AssertionError("Greeting should stay local")
            def research(self, *a):
                raise AssertionError("Greeting should not research")
            def synthesize(self, *a):
                raise AssertionError("Greeting should not synthesize")
        result = TripConversation(Runtime()).ask("Hi, how are you?")
        self.assertIn("thanks", result.reply)
        self.assertEqual(result.actions, [])

    def test_required_question_survives_closure(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, inp):
                return RouterDecision(actions=[Capability.VISA], intent_quote=inp.message), {}
            def research(self, *a):
                raise AssertionError("Missing passport should block research")
        chat = TripConversation(Runtime(), current_date=date(2027, 1, 1))
        chat.state = ConversationState(context=TripContext(destination="Georgia"))
        result = chat.ask("Give me a final answer on whether I need a visa.")
        self.assertIn("passport nationality", result.reply.lower())