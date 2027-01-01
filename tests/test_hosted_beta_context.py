"""Phase 5D.1: synthetic regressions from the hosted conversation, no API calls."""
from datetime import date
from decimal import Decimal
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from trip_planner.models.conversation import (
    Capability, CombinedTurnDecision, ConversationProposal, ConversationState,
    ContextUpdate, DiscoveryOption, Message, RouterDecision, RouterInput, TripContext,
)
from trip_planner.services.conversation_policy import (
    _value, explicit_retained_selection, prepare_decision,
)
from trip_planner.services.structured_output import (
    combined_decision, confirmed_itinerary_restatement, validate_context_rows,
)

TODAY = date(2027, 1, 1)
REPLAN = "Reduce the trip to four days and the budget to ₹45,000 without compromising too much on the experience."


def shortlist():
    return ConversationState(context=TripContext(origin="Bengaluru", duration_days=5, travel_scope="domestic"),
        discoveries=[DiscoveryOption(city_or_region=city, country="India", rationale="Nature")
                     for city in ("Sakleshpur", "Chikkamagaluru", "Bandipur")],
        last_recommended_candidate="Chikkamagaluru, India")


def replan_proposal(message=REPLAN):
    return ConversationProposal(execution_type="specialist", actions=["itinerary"], intent_quote=message,
        material_context_change=True, updates=[
            {"field":"duration_days","values":["4"],"quote":"four days"},
            {"field":"total_budget","values":["45000","INR"],"quote":"₹45,000"}])


class HostedBetaPolicyTests(TestCase):
    def test_rupee_budget_extract_and_validate(self):
        for message, amount in (("Our total budget is ₹60,000.", 60000),
                                ("Our budget is ₹1,20,000.", 120000)):
            with self.subTest(message=message):
                p = ConversationProposal(execution_type="direct_reply", intent_quote=message,
                    material_context_change=True, reply="Okay.")
                delta, rejected = validate_context_rows(p, message, context=TripContext())
                row = next(r for r in delta.updates if r.field == "total_budget")
                self.assertFalse(rejected)
                self.assertEqual(_value(row, TODAY), {"amount": str(amount), "currency":"INR"})
                resolved, _, routing = prepare_decision(ConversationState(),
                    RouterDecision(intent_quote=message, updates=delta.updates), message, TODAY, split=True)
                self.assertEqual(resolved.context.constraints.total_budget.amount, Decimal(amount))
                self.assertFalse(routing["rejected_updates"])

    def test_rupee_amount_and_currency_cannot_be_invented(self):
        for values in (["60000", "AED"], ["45000", "INR"]):
            with self.assertRaises(ValueError):
                _value(ContextUpdate(field="total_budget", values=values,
                        quote="Our budget is ₹60,000 for 45000 people."), TODAY)

    def test_ambiguous_budget_not_literal_recovered(self):
        for message in ("Our budget is ₹60,000 or ₹80,000.", "Our budget is ₹5,000 per night."):
            p = ConversationProposal(execution_type="direct_reply", reply="Okay.")
            rows, _ = validate_context_rows(p, message)
            self.assertFalse(any(r.field == "total_budget" for r in rows.updates))

    def test_selection_with_research_both_explicit_and_referential(self):
        for phrase in ("your recommendation", "Chikkamagaluru", "Chikkamagaluru, India"):
            message = f"Let's go with {phrase}. How are the road conditions?"
            state = shortlist()
            candidate, quote = explicit_retained_selection(state, message)
            resolved, _, routing = prepare_decision(state, RouterDecision(actions=["transport"],
                intent_quote=message, updates=[ContextUpdate(field="destination",
                    values=[candidate.city_or_region], quote=quote)]), message, TODAY, split=True)
            self.assertEqual(resolved.context.destination, "Chikkamagaluru")
            self.assertEqual(resolved.context.destination_country, "India")
            self.assertEqual(resolved.actions, [Capability.TRANSPORT])
            self.assertFalse(routing["rejected_updates"])

    def test_selection_requires_clear_current_acceptance(self):
        state = shortlist()
        for message in ("How are the roads to Chikkamagaluru?",
                        "Let's go with Chikkamagaluru or Sakleshpur.",
                        "Let's go with your recommendation. Actually, let's switch."):
            self.assertIsNone(explicit_retained_selection(state, message))
        state.last_recommended_candidate = None
        self.assertIsNone(explicit_retained_selection(state, "Let's go with your recommendation."))

    def test_replan_already_confirmed_is_not_missing_material(self):
        ctx = TripContext(origin="Bengaluru", destination="Chikkamagaluru", duration_days=4,
            constraints={"total_budget":{"amount":"45000","currency":"INR"}})
        p = replan_proposal()
        task = RouterInput(context=ctx, recent_messages=[], candidate_names=[], available_reports=[],
                           message=REPLAN, current_date=TODAY)
        rows, rejected = validate_context_rows(p, REPLAN, context=ctx)
        self.assertTrue(confirmed_itinerary_restatement(p, task, rows, rejected))
        decision = combined_decision(p.model_copy(update={"material_context_change":False}), ctx,
                                     validated=rows, rejected=rejected)
        self.assertEqual(decision.actions, [Capability.ITINERARY])
        self.assertFalse(decision.context_extraction_required)
        self.assertFalse(confirmed_itinerary_restatement(p.model_copy(update={"replace_trip_location":True}), task, rows, rejected))
        self.assertFalse(confirmed_itinerary_restatement(p, task, rows, [{"field":"start_date","reason":"ungrounded_quote"}]))
        self.assertFalse(confirmed_itinerary_restatement(p, task.model_copy(update={"message":"Change my dates"}), rows, rejected))

    def test_changed_replan_still_updates_both_values(self):
        ctx = TripContext(destination="Chikkamagaluru", duration_days=5,
                          constraints={"total_budget":{"amount":"60000","currency":"INR"}})
        p = replan_proposal()
        rows, rejected = validate_context_rows(p, REPLAN, context=ctx)
        self.assertFalse(rejected)
        resolved, _, routing = prepare_decision(ConversationState(context=ctx),
            RouterDecision(actions=["itinerary"], intent_quote=REPLAN, updates=rows.updates),
            REPLAN, TODAY, split=True)
        self.assertEqual(resolved.context.duration_days, 4)
        self.assertEqual(resolved.context.constraints.total_budget.amount, Decimal(45000))
        self.assertFalse(routing["rejected_updates"])


@skipUnless(find_spec("crewai"), "CrewAI runtime unavailable")
class HostedBetaFlowTests(TestCase):
    def test_assistant_offer_is_visible_to_concierge(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.hotel import HotelResearchReport
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession
        question = "Would you like me to help you choose between these resorts based on your driving route?"
        class Runtime:
            def interpret(self, inp):
                assert inp.recent_messages[-1].text.endswith(question)
                return CombinedTurnDecision(execution_type="specialist", actions=["hotel"],
                    intent_quote=inp.message, context_extraction_required=False), {"stage":"understand_turn"}
            def research(self, action, inp):
                return HotelResearchReport(), ResearchSession("hotel","test",ResearchBudget()), {"stage":"chat_hotel"}
        chat = TripConversation(Runtime(), current_date=TODAY)
        chat.state.context = TripContext(destination="Chikkamagaluru")
        chat.state.history = [Message(role="assistant", text="Long resort report. " * 300 + "\n\n" + question)]
        self.assertEqual(chat.ask("yes").actions, [Capability.HOTEL])

    def test_selection_is_grounded_even_if_model_omits_row(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.transportation import TransportationReport
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession
        class Runtime:
            def interpret(self, inp):
                assert inp.last_recommended_candidate == "Chikkamagaluru, India"
                return CombinedTurnDecision(execution_type="specialist", actions=["transport"],
                    intent_quote=inp.message, context_extraction_required=True,
                    material_context_change=True), {"stage":"understand_turn"}
            def research(self, action, inp):
                assert inp.context.destination == "Chikkamagaluru"
                return TransportationReport(), ResearchSession("transport","test",ResearchBudget()), {"stage":"chat_transport"}
        chat = TripConversation(Runtime(), current_date=TODAY)
        chat.state = shortlist()
        result = chat.ask("Let's go with your recommendation. How are the road conditions?")
        self.assertEqual(result.actions, [Capability.TRANSPORT])
        self.assertEqual(chat.state.context.destination, "Chikkamagaluru")
        self.assertIsNone(chat.state.last_recommended_candidate)

    def test_runtime_repeated_replan_preserves_action_without_repair(self):
        from unittest.mock import patch
        from trip_planner.llm import LLMOverrides
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        ctx = TripContext(origin="Bengaluru", destination="Chikkamagaluru", duration_days=4,
            constraints={"total_budget":{"amount":"45000","currency":"INR"}})
        task = RouterInput(context=ctx, recent_messages=[], candidate_names=[], available_reports=[],
                           message=REPLAN, current_date=TODAY)
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4.1"))
        with patch.object(UnderstandTurnTask,"build_agent"), patch.object(UnderstandTurnTask,"build"), \
             patch.object(runtime,"_execute",return_value=(replan_proposal(),{"token_usage":{}})) as execute:
            decision, metric = runtime.interpret(task)
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(metric["context_confirmed_restatement"])
        self.assertFalse(decision.context_extraction_required)
        self.assertEqual(decision.actions, [Capability.ITINERARY])

    def test_recommendation_reference_is_only_retained_for_next_turn(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, inp):
                return CombinedTurnDecision(execution_type="specialist", actions=["discovery"],
                    context_extraction_required=False, intent_quote=inp.message,
                    retained_view="recommend_one", selected_candidate="Chikkamagaluru, India",
                    compare_previous_candidates=True), {"stage":"understand_turn"}
            def research(self, *args):
                raise AssertionError("Retained recommendation must not research again")
        chat = TripConversation(Runtime(), current_date=TODAY)
        chat.state = shortlist()
        chat.state.last_recommended_candidate = None
        result = chat.ask("Which is best?")
        self.assertTrue(result.routing["research_reused"])
        self.assertEqual(chat.state.last_recommended_candidate, "Chikkamagaluru, India")
        chat.ask("Hi")
        self.assertIsNone(chat.state.last_recommended_candidate)