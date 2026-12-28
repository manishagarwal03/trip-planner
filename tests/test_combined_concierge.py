"""Regression tests for one-call intent + context. Never use live providers."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from pydantic import ValidationError
from trip_planner.models.conversation import (
    Capability, CombinedTurnDecision, ConversationProposal, ConversationState,
    ContextUpdate, PartialTravellerGroup, RouterDecision, RouterInput, TripContext,
)
from trip_planner.services.conversation_policy import prepare_decision, can_continue_without_context
from trip_planner.services.structured_output import combined_decision, validate_context_rows

TODAY = date(2026, 12, 28)


def confirmed():
    return TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia",
                       duration_days=5, travellers=PartialTravellerGroup(adults=2,
                           children_count=1, children_ages=[9]))


def apply(proposal, context, message):
    rows, rejected = validate_context_rows(proposal, message, context=context)
    decision = combined_decision(proposal, context, validated=rows, rejected=rejected)
    adapter = RouterDecision(**decision.model_dump(exclude={"updates","material_context_change",
        "context_extraction_required","context_extraction_optional","replace_trip_location"}),
        updates=decision.updates)
    resolved, _, routing = prepare_decision(ConversationState(context=context), adapter,
        message, TODAY, split=True, replace_trip_location=decision.replace_trip_location,
        pre_rejected=rejected)
    return decision, resolved, routing


class CombinedContractTests(TestCase):
    def test_flat_wire_has_simple_rows_and_action_enum(self):
        schema = ConversationProposal.model_json_schema()
        self.assertEqual(set(schema["$defs"]["Capability"]["enum"]),
            {"discovery","transport","hotel","visa","itinerary","complete"})
        row = schema["$defs"]["ContextUpdateProposal"]
        self.assertEqual(row["properties"]["field"]["type"], "string")
        self.assertNotIn("maxItems", schema["properties"]["updates"])
        self.assertNotIn("context_extraction_required", schema["properties"])

    def test_preferences_are_retained_for_future_turn(self):
        message = "Compare hotels with parking and vegetarian breakfast"
        p = ConversationProposal(execution_type="specialist", actions=["hotel"], intent_quote=message,
            updates=[{"field":"accommodation_preferences","values":["parking","vegetarian breakfast"],
                      "quote":"parking and vegetarian breakfast"}])
        decision, resolved, routing = apply(p, confirmed(), message)
        self.assertTrue(decision.context_extraction_optional)
        self.assertEqual(resolved.actions, [Capability.HOTEL])
        self.assertEqual(resolved.context.accommodation_preferences, ["parking","vegetarian breakfast"])
        self.assertFalse(routing["rejected_updates"])
        # A later query can omit the preferences entirely; they survive.
        next_p = ConversationProposal(execution_type="specialist", actions=["hotel"],
                                      intent_quote="Show cheaper options")
        _, next_result, _ = apply(next_p, resolved.context, "Show cheaper options")
        self.assertEqual(next_result.context.accommodation_preferences, ["parking","vegetarian breakfast"])

    def test_pure_route_has_no_context_updates(self):
        msg = "How long is the drive from Tbilisi to Kazbegi?"
        p = ConversationProposal(execution_type="tool", actions=["transport"], intent_quote=msg,
            tool_name="route", tool_arguments='{"origin":"Tbilisi","destination":"Kazbegi","travel_mode":"DRIVE"}',
            response_mode="direct_render")
        decision, resolved, _ = apply(p, confirmed(), msg)
        self.assertFalse(decision.context_extraction_required)
        self.assertEqual(resolved.context, confirmed())
        self.assertEqual(decision.tool_name, "route")

    def test_missing_material_and_bad_quotes_dont_become_optional(self):
        msg = "Change the date to 2027-02-17 and compare hotels"
        p = ConversationProposal(execution_type="specialist", actions=["hotel"], intent_quote=msg,
            material_context_change=True, updates=[
                {"field":"start_date","values":["2027-02-17"],"quote":"old quote"},
                {"field":"accommodation_preferences","values":["parking"],"quote":"old parking"}])
        rows, rejects = validate_context_rows(p,msg,context=confirmed())
        decision = combined_decision(p,confirmed(),validated=rows,rejected=rejects)
        self.assertTrue(decision.context_extraction_required)
        self.assertFalse(decision.context_extraction_optional)
        self.assertFalse(can_continue_without_context(decision,confirmed(),rejects))
        self.assertFalse(decision.updates)

    def test_row_field_classification_is_local(self):
        msg = "Depart 2027-02-17 and find hotels"
        p = ConversationProposal(execution_type="specialist", actions=["hotel"], intent_quote=msg,
            updates=[{"field":"start_date","values":["2027-02-17"],"quote":"2027-02-17"}])
        decision, resolved, _ = apply(p,confirmed(),msg)
        self.assertFalse(decision.context_extraction_optional)
        self.assertTrue(decision.context_extraction_required)
        self.assertEqual(resolved.context.start_date,date(2027,2,17))

    def test_material_flag_without_rows_stays_required(self):
        p=ConversationProposal(execution_type="specialist",actions=["hotel"],
            material_context_change=True,intent_quote="Change my dates")
        rows,rejected=validate_context_rows(p,"Change my dates",context=confirmed())
        decision=combined_decision(p,confirmed(),validated=rows,rejected=rejected)
        self.assertTrue(decision.context_extraction_required)
        self.assertFalse(decision.context_extraction_optional)

    def test_invalid_tool_contract_is_rejected(self):
        p=ConversationProposal(execution_type="tool",actions=["hotel"],intent_quote="Find rooms",
            tool_name="flights",response_mode="direct_render",tool_arguments="{}")
        with self.assertRaises(ValidationError):
            combined_decision(p,confirmed())

    def test_input_separation(self):
        inp=RouterInput(context=confirmed(),recent_messages=[],candidate_names=[],available_reports=[],
                        message="New question",current_date=TODAY)
        data=inp.to_crew_inputs()
        self.assertEqual(data["latest_message"],"New question")
        self.assertIn("Dubai",data["confirmed_context"])
        self.assertNotIn("Dubai",data["routing_context"])


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class CombinedRuntimeTests(TestCase):
    def make_runtime(self):
        from trip_planner.llm import LLMOverrides
        from trip_planner.services.conversation_runtime import ConversationRuntime
        return ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))

    def test_one_call_for_preferences_and_intent(self):
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        msg="Compare hotels with parking"
        inp=RouterInput(context=confirmed(),message=msg,current_date=TODAY,
                        recent_messages=[],candidate_names=[],available_reports=[])
        p=ConversationProposal(execution_type="specialist",actions=["hotel"],intent_quote=msg,
            updates=[{"field":"accommodation_preferences","values":["parking"],"quote":"parking"}])
        runtime=self.make_runtime()
        with patch.object(UnderstandTurnTask,"build_agent"), patch.object(UnderstandTurnTask,"build"), \
            patch.object(runtime,"_execute",return_value=(p,{"token_usage":{"successful_requests":1}})) as execute:
            result,metric=runtime.interpret(inp)
        self.assertIsInstance(result,CombinedTurnDecision)
        self.assertEqual(execute.call_count,1)
        self.assertTrue(metric["context_handled_inline"])
        self.assertEqual(result.updates[0].values,["parking"])

    def test_repair_preserves_first_intent_and_valid_fields(self):
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        msg="Compare hotels departing 2027-02-17 with parking"
        inp=RouterInput(context=confirmed(),message=msg,current_date=TODAY,
                        recent_messages=[],candidate_names=[],available_reports=[])
        first=ConversationProposal(execution_type="specialist",actions=["hotel"],intent_quote=msg,
            material_context_change=True, updates=[
                {"field":"start_date","values":["2027-02-17"],"quote":""},
                {"field":"accommodation_preferences","values":["parking"],"quote":"parking"}])
        repair=ConversationProposal(execution_type="specialist",actions=["visa"],intent_quote=msg,
            updates=[{"field":"start_date","values":["2027-02-17"],"quote":"2027-02-17"}])
        runtime=self.make_runtime()
        with patch.object(UnderstandTurnTask,"build_agent"), patch.object(UnderstandTurnTask,"build"), \
             patch.object(runtime,"_execute",side_effect=[(first,{"token_usage":{"total_tokens":100}}),
                              (repair,{"token_usage":{"total_tokens":80}})]) as execute:
            decision,metric=runtime.interpret(inp)
        self.assertEqual(execute.call_count,2)
        self.assertEqual(decision.actions,["hotel"])
        self.assertEqual({u.field.value for u in decision.updates},{"start_date","accommodation_preferences"})
        self.assertFalse(metric["context_rejected_updates"])
        self.assertEqual(metric["token_usage"]["total_tokens"],180)

    def test_real_flow_never_calls_legacy_extractor(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.services.research import ResearchSession
        from trip_planner.models.research import ResearchBudget
        from trip_planner.models.hotel import HotelResearchReport

        class Runtime:
            calls=0
            def interpret(self, inp):
                self.calls+=1
                rows = [] if self.calls > 1 else [
                    ContextUpdate(field="accommodation_preferences",values=["parking","vegetarian breakfast"],
                                  quote="parking and vegetarian breakfast")]
                return CombinedTurnDecision(execution_type="specialist",actions=["hotel"],
                    intent_quote=inp.message,updates=rows,context_extraction_required=bool(rows),
                    context_extraction_optional=bool(rows)), {"stage":"understand_turn"}
            def extract_context(self, inp):
                raise AssertionError("Combined turn must not call legacy extractor")
            def research(self, action, inp):
                assert inp.context.accommodation_preferences == ["parking","vegetarian breakfast"]
                return HotelResearchReport(), ResearchSession("hotel","test",ResearchBudget()), {"stage":"chat_hotel"}

        runtime=Runtime()
        chat=TripConversation(runtime,current_date=TODAY)
        chat.state.context=confirmed()
        result=chat.ask("Compare hotels with parking and vegetarian breakfast")
        self.assertEqual(result.actions,["hotel"])
        self.assertTrue(result.routing["context_handled_inline"])
        self.assertEqual(chat.ask("Show cheaper hotels").actions,["hotel"])
        self.assertEqual(runtime.calls,2)
        self.assertEqual(chat.state.context.accommodation_preferences,["parking","vegetarian breakfast"])

    def test_combined_missing_material_blocks_specialist(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, inp):
                return CombinedTurnDecision(execution_type="specialist",actions=["hotel"],
                    intent_quote=inp.message,material_context_change=True,
                    context_extraction_required=True), {"stage":"understand_turn"}
            def extract_context(self, inp):
                raise AssertionError("No separate extractor call")
            def research(self,*args):
                raise AssertionError("Unconfirmed material change must block research")
        chat=TripConversation(Runtime(),current_date=TODAY)
        chat.state.context=confirmed()
        result=chat.ask("Change dates and find hotels")
        self.assertFalse(result.actions)
        self.assertTrue(result.routing["context_extraction_failed"])
        self.assertEqual(chat.state.context,confirmed())


    def test_material_flag_and_only_soft_update_blocks_paid_research(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, inp):
                return CombinedTurnDecision(execution_type="specialist",actions=["hotel"],
                    intent_quote=inp.message,material_context_change=True,
                    context_extraction_required=True, updates=[
                        ContextUpdate(field="accommodation_preferences",values=["parking"],quote="parking")]), {"stage":"understand_turn"}
            def research(self,*args):
                raise AssertionError("A soft-only update cannot fulfill a required material change")
        chat=TripConversation(Runtime(),current_date=TODAY)
        chat.state.context=confirmed()
        result=chat.ask("Change our departure date and compare hotels with parking")
        self.assertFalse(result.actions)
        self.assertTrue(result.routing["context_extraction_failed"])
        self.assertEqual(chat.state.context,confirmed())