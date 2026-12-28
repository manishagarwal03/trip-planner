"""Phase 3.3F.2 contract and pure policy tests. No live providers."""
import json
from datetime import date
from unittest import TestCase
from pydantic import ValidationError

from trip_planner.models.conversation import (
    ContextExtraction, ContextUpdate, ConversationState, IntentDecision,
    RouterDecision, TripContext,
)
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.lookup_policy import validate_lookup, LookupClarification

TODAY = date(2026, 12, 28)


def update(field, value, quote):
    return ContextUpdate(field=field, values=value if isinstance(value, list) else [value], quote=quote)


def advance(state, message, intent, updates=()):
    # Same typed compatibility adapter as Flow; policy does not call an LLM.
    adapter = RouterDecision(**intent.model_dump(exclude={
        "context_extraction_required", "context_extraction_optional", "replace_trip_location"}), updates=list(updates))
    return prepare_decision(state, adapter, message, TODAY, split=True,
                            replace_trip_location=intent.replace_trip_location)


class SplitContractTests(TestCase):
    def test_schemas_independent(self):
        self.assertNotIn("updates", IntentDecision.model_json_schema()["properties"])
        self.assertEqual(set(ContextExtraction.model_json_schema()["properties"]), {"updates"})
        self.assertEqual(IntentDecision.model_json_schema()["properties"]["execution_type"]["type"], "string")

    def test_invalid_modes_rejected(self):
        examples = [
            dict(execution_type="specialist", actions=[]),
            dict(execution_type="direct_reply", actions=["hotel"], reply="okay"),
            dict(execution_type="clarification", follow_up_question=""),
            dict(execution_type="tool", actions=["hotel"], tool_name="flights", response_mode="direct_render", tool_arguments="{}"),
            dict(execution_type="tool", actions=["transport"], tool_name="route", response_mode="direct_render", tool_arguments="[]"),
            dict(execution_type="specialist", actions=["hotel"], tool_name="places"),
            dict(execution_type="direct_reply", reply="okay", replace_trip_location=True),
        ]
        for fields in examples:
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                IntentDecision(context_extraction_required=False, intent_quote="request", **fields)

    def test_valid_research_and_direct(self):
        IntentDecision(execution_type="specialist", actions=["hotel"],
                       intent_quote="compare hotels", context_extraction_required=False)
        IntentDecision(execution_type="tool", actions=["transport"], intent_quote="route",
                       context_extraction_required=False, tool_name="route",
                       tool_arguments='{"origin":"Tbilisi","destination":"Kazbegi"}',
                       response_mode="direct_render")
        IntentDecision(execution_type="direct_reply", reply="Hello", context_extraction_required=False)

    def test_setup_applies_explicit_family(self):
        message = "I am planning a five-day family trip from Dubai to Tbilisi, Georgia, for two adults and one nine-year-old child."
        intent = IntentDecision(execution_type="direct_reply", context_extraction_required=True,
                                intent_quote=message, reply="Okay.")
        decision, _, routing = advance(ConversationState(), message, intent, [
            update("origin", "Dubai", "from Dubai"),
            update("destination", "Tbilisi", "to Tbilisi"),
            update("destination_country", "Georgia", "Georgia"),
            update("duration_days", "5", "five-day"),
            update("adults", "2", "two adults"),
            update("children_count", "1", "one nine-year-old child"),
            update("children_ages", "9", "one nine-year-old child"),
            update("residence_country", "United Arab Emirates", "Dubai"),
        ])
        self.assertEqual(decision.context.origin, "Dubai")
        self.assertEqual(decision.context.travellers.children_count, 1)
        self.assertEqual(decision.context.travellers.children_ages, [9])
        self.assertEqual(decision.context.destination_country, "Georgia")
        self.assertIsNone(decision.context.residence_country)
        self.assertEqual(routing["rejected_updates"][0]["field"], "residence_country")
        self.assertEqual(decision.actions, [])

    def test_trip_location_protected_even_when_intent_is_wrong(self):
        state = ConversationState(context=TripContext(origin="Dubai", destination="Tbilisi",
                                                       destination_country="Georgia"))
        message = "Would a day trip from Tbilisi to Stepantsminda be practical?"
        mistaken = IntentDecision(execution_type="direct_reply", context_extraction_required=True,
                                  intent_quote=message, reply="Okay.")
        decision, _, routing = advance(state, message, mistaken, [
            update("destination", "Stepantsminda", "to Stepantsminda"),
            update("origin", "Tbilisi", "from Tbilisi"),
        ])
        self.assertEqual(decision.context, state.context)
        self.assertEqual({r["reason"] for r in routing["rejected_updates"]},
                         {"confirmed_location_protected"})

    def test_no_implicit_context_mutation_when_extraction_skipped(self):
        state = ConversationState(context=TripContext(origin="Dubai", destination="Tbilisi",
                                                       destination_country="Georgia"))
        message = "How long to drive to Kazbegi?"
        intent = IntentDecision(execution_type="specialist", actions=["transport"],
                                intent_quote=message, context_extraction_required=False)
        decision, _, _ = advance(state, message, intent)
        self.assertEqual(decision.context, state.context)
        self.assertEqual(decision.actions, ["transport"])

    def test_explicit_trip_change_allowed_and_clears_scope(self):
        state = ConversationState(context=TripContext(origin="Dubai", destination="Tbilisi",
            destination_country="Georgia", base_city="Tbilisi", places_of_interest=["Kazbegi"]))
        message = "Change our destination to Armenia instead."
        intent = IntentDecision(execution_type="direct_reply", context_extraction_required=True,
                                replace_trip_location=True, intent_quote=message, reply="Okay.")
        decision, _, _ = advance(state, message, intent, [update("destination", "Armenia", message)])
        self.assertEqual(decision.context.destination, "Armenia")
        self.assertIsNone(decision.context.base_city)
        self.assertEqual(decision.context.places_of_interest, [])

    def test_invalid_replacement_rolls_back_and_stops_research(self):
        state = ConversationState(context=TripContext(origin="Dubai", destination="Tbilisi",
                                                       destination_country="Georgia"))
        message = "Change our destination to Armenia and compare hotels."
        intent = IntentDecision(execution_type="specialist", actions=["hotel"],
                                context_extraction_required=True, replace_trip_location=True,
                                intent_quote=message)
        decision, _, _ = advance(state, message, intent, [
            update("destination", "Armenia", "Armenia"),
            update("destination_country", "France", "Armenia")])
        self.assertEqual(decision.context, state.context)
        self.assertEqual(decision.actions, [])

    def test_itinerary_units_dates_and_pace(self):
        message = "Create a relaxed itinerary departing 2027-02-15, nonstop only, maximum 240 minutes per direction."
        intent = IntentDecision(execution_type="specialist", actions=["itinerary"],
                                intent_quote=message, context_extraction_required=True)
        decision, _, routing = advance(ConversationState(), message, intent, [
            update("start_date", "2027-02-15", "departing 2027-02-15"),
            update("itinerary_pace", "relaxed", "relaxed"),
            update("max_flight_hours", "4", "maximum 240 minutes per direction"),
            update("direct_flights_only", "true", "nonstop only")])
        self.assertEqual(decision.context.start_date, date(2027, 2, 15))
        self.assertEqual(decision.context.constraints.max_flight_hours, 4)
        self.assertTrue(decision.context.constraints.direct_flights_only)
        self.assertEqual(decision.context.itinerary_pace, "relaxed")
        self.assertFalse(routing["rejected_updates"])

    def test_places_constructs_query_with_grounded_location(self):
        state = ConversationState(context=TripContext(destination="Tbilisi",
                                                       destination_country="Georgia"))
        msg = "Find vegetarian restaurants."
        intent = IntentDecision(execution_type="tool", actions=["itinerary"],
            context_extraction_required=False, intent_quote=msg, tool_name="places",
            response_mode="direct_render",
            tool_arguments=json.dumps({"query":"vegetarian restaurants", "location":"Tbilisi, Georgia"}))
        lookup = validate_lookup(intent, state, msg, ["places"])
        self.assertEqual(lookup.params.query, "vegetarian restaurants in Tbilisi, Georgia")
        with self.assertRaises(LookupClarification):
            validate_lookup(intent, ConversationState(), msg, ["places"])


from importlib.util import find_spec
from unittest import skipUnless
from unittest.mock import patch


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class StructuredRuntimeTests(TestCase):
    def test_one_correction_for_invalid_structured_output(self):
        from trip_planner.models.conversation import RouterInput, ConversationProposal
        from trip_planner.services.conversation_runtime import ConversationRuntime, InvalidStructuredOutput
        from trip_planner.llm import LLMOverrides
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        task_input = RouterInput(context=TripContext(), recent_messages=[], candidate_names=[],
            available_reports=[], message="Compare hotels", current_date=TODAY)
        output = ConversationProposal(execution_type="specialist",
                                actions=["hotel"], intent_quote="Compare hotels")
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", side_effect=[
                 InvalidStructuredOutput("invalid", {"successful_requests": 1, "total_tokens": 100}),
                 (output, {"stage": "understand_turn",
                           "token_usage": {"successful_requests": 1, "total_tokens": 120}})]) as execute:
            result, metric = runtime.interpret(task_input)
        self.assertEqual(result.actions, output.actions)
        self.assertEqual(result.execution_type, output.execution_type)
        self.assertFalse(result.updates)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(metric["token_usage"]["total_tokens"], 220)
        self.assertEqual(metric["structured_attempts"], 2)
        self.assertTrue(execute.call_args_list[1].args[2].retry_hint)

    def test_no_network_error_retry(self):
        from trip_planner.models.conversation import RouterInput
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.llm import LLMOverrides
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        task_input = RouterInput(context=TripContext(), recent_messages=[], candidate_names=[],
            available_reports=[], message="Compare hotels", current_date=TODAY)
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", side_effect=TimeoutError("timeout")) as execute:
            with self.assertRaises(TimeoutError):
                runtime.interpret(task_input)
        self.assertEqual(execute.call_count, 1)