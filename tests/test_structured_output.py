"""Regression tests; no live API calls or paid tools."""
from datetime import date
from unittest import TestCase
from pydantic import ValidationError

from trip_planner.models.conversation import (
    IntentProposal, IntentDecision, ContextExtractionProposal, ConversationState,
    RouterDecision, TripContext,
)
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.structured_output import validate_context_rows, safe_validation_errors


class WireContractTests(TestCase):
    def test_action_schema_is_constrained(self):
        schema = IntentProposal.model_json_schema()
        self.assertEqual(set(schema["$defs"]["Capability"]["enum"]),
            {"discovery", "transport", "hotel", "visa", "itinerary", "complete"})
        with self.assertRaises(ValidationError):
            IntentProposal(execution_type="specialist",
                context_extraction_required=False, actions=["flight"])

    def test_cross_field_contract_stays_local(self):
        proposal = IntentProposal(execution_type="specialist", context_extraction_required=False)
        with self.assertRaises(ValidationError):
            IntentDecision.model_validate(proposal.model_dump())

    def test_invalid_rows_do_not_discard_valid_context(self):
        message = "Five days from Dubai to Tbilisi, Georgia."
        proposal = ContextExtractionProposal(updates=[
            {"field": "origin", "values": ["Dubai"], "quote": "from Dubai"},
            {"field": "duration_days", "values": ["5"], "quote": ""},
            {"field": "adults", "values": ["2"], "quote": "x" * 501},
            {"field": "destination", "values": ["Tbilisi, Georgia"], "quote": "Tbilisi, Georgia"},
            {"field": "unknown", "quote": "Dubai"},
            {"field": "residence_country", "values": ["India"], "quote": "India"},
        ])
        result, rejected = validate_context_rows(proposal, message)
        self.assertEqual([u.field.value for u in result.updates], ["origin", "destination"])
        self.assertEqual([r["reason"] for r in rejected],
                         ["invalid_quote", "invalid_quote", "invalid_field", "ungrounded_quote"])
        decision, _, routing = prepare_decision(ConversationState(),
            RouterDecision(updates=result.updates), message, date(2026, 12, 28),
            split=True, pre_rejected=rejected)
        self.assertEqual(decision.context.origin, "Dubai")
        self.assertEqual(decision.context.destination, "Tbilisi")
        self.assertEqual(decision.context.destination_country, "Georgia")
        self.assertEqual(routing["rejected_updates"], rejected)

    def test_qualified_location_does_not_override_confirmed_country(self):
        message = "Tbilisi, Georgia"
        proposal = ContextExtractionProposal(updates=[
            {"field": "destination", "values": [message], "quote": message}])
        result, _ = validate_context_rows(proposal, message)
        state = ConversationState(context=TripContext(destination="Paris", destination_country="France"))
        decision, _, routing = prepare_decision(state, RouterDecision(updates=result.updates),
            message, date(2026, 12, 28), split=True)
        self.assertEqual(decision.context, state.context)
        self.assertEqual(routing["rejected_updates"][0]["reason"], "confirmed_location_protected")

    def test_country_inferred_for_same_confirmed_city(self):
        message = "Tbilisi, Georgia"
        proposal = ContextExtractionProposal(updates=[
            {"field": "destination", "values": [message], "quote": message}])
        result, _ = validate_context_rows(proposal, message)
        state = ConversationState(context=TripContext(destination="Tbilisi"))
        decision, _, _ = prepare_decision(state, RouterDecision(updates=result.updates),
            message, date(2026, 12, 28), split=True)
        self.assertEqual(decision.context.destination_country, "Georgia")

    def test_unsafe_replacement_rolls_back_when_wire_row_rejected(self):
        message = "Change destination to Armenia."
        proposal = ContextExtractionProposal(updates=[
            {"field": "destination", "values": ["Armenia"], "quote": "Armenia"},
            {"field": "destination_country", "values": ["Armenia"], "quote": ""}])
        result, rejected = validate_context_rows(proposal, message)
        state = ConversationState(context=TripContext(destination="Paris", destination_country="France"))
        decision, _, _ = prepare_decision(state, RouterDecision(updates=result.updates),
            message, date(2026, 12, 28), split=True, replace_trip_location=True, pre_rejected=rejected)
        self.assertEqual(decision.context, state.context)

    def test_errors_exclude_raw_input(self):
        try:
            IntentProposal(execution_type="specialist",
                context_extraction_required=False, actions=["SECRET_INVALID_ACTION"])
        except ValidationError as exc:
            errors = safe_validation_errors(exc)
        self.assertNotIn("SECRET_INVALID_ACTION", str(errors))
        self.assertEqual(errors[0]["location"], "actions.0")


from importlib.util import find_spec
from unittest import skipUnless
from unittest.mock import patch


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class RuntimeRecoveryTests(TestCase):
    def test_context_repair_preserves_good_rows_and_counts_attempts(self):
        from trip_planner.models.conversation import ContextExtractionInput
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.tasks.chat.context import ExtractContextTask
        from trip_planner.llm import LLMOverrides
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        inp = ContextExtractionInput(context=TripContext(), message="Five days from Dubai.",
                                     current_date=date(2026, 12, 28))
        first = ContextExtractionProposal(updates=[
            {"field": "duration_days", "values": ["5"], "quote": ""},
            {"field": "origin", "values": ["Dubai"], "quote": "Dubai"}])
        repaired = ContextExtractionProposal(updates=[
            {"field": "duration_days", "values": ["5"], "quote": "Five days"},
            {"field": "origin", "values": ["Paris"], "quote": "Dubai"}])
        def metric(tokens):
            return {"stage": "extract_context", "token_usage": {"total_tokens": tokens}}
        with patch.object(ExtractContextTask, "build_agent"), patch.object(ExtractContextTask, "build"), \
             patch.object(runtime, "_execute", side_effect=[(first, metric(100)), (repaired, metric(120))]) as execute:
            result, metrics = runtime.extract_context(inp)
        self.assertEqual([(u.field.value, u.values) for u in result.updates],
                         [("origin", ["Dubai"]), ("duration_days", ["5"])])
        self.assertEqual(metrics["structured_attempts"], 2)
        self.assertEqual(metrics["token_usage"]["total_tokens"], 220)
        self.assertFalse(metrics["context_rejected_updates"])
        self.assertIn("duration_days", execute.call_args_list[1].args[2].retry_hint)

    def test_terminal_router_error_returns_no_action_with_failed_metric(self):
        from trip_planner.models.conversation import RouterInput
        from trip_planner.services.conversation_runtime import ConversationRuntime, InvalidStructuredOutput
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        from trip_planner.llm import LLMOverrides
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        inp = RouterInput(context=TripContext(), recent_messages=[], candidate_names=[],
                          available_reports=[], message="Compare hotels", current_date=date(2026, 12, 28))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", side_effect=InvalidStructuredOutput("bad output")) as execute:
            decision, metric = runtime.interpret(inp)
        self.assertFalse(decision.actions)
        self.assertTrue(metric["failed"])
        self.assertEqual(metric["failed_structured_attempts"], 2)
        self.assertEqual(metric["unreported_usage_attempts"], 2)
        self.assertEqual(execute.call_count, 2)
