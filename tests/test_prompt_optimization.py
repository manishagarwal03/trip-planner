"""H.2A: compact inputs and scoped advisory regression without API calls."""
from datetime import date
from importlib.util import find_spec
import json
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.benchmark_agent_tools import safe_metric
from trip_planner.models.conversation import (
    Capability, ConversationProposal, Message, PendingAction, RouterInput,
    SpecialistInput, TripContext,
)
from trip_planner.models.specialist import Finding
from trip_planner.services.structured_output import can_research_advisory_transport

TODAY = date(2026, 12, 28)
EXCURSION = ("Would a day trip from Tbilisi, Georgia to Stepantsminda, Georgia "
             "be practical for our family? Compare driving time, road restrictions and trade-offs.")


def context():
    return TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia",
        duration_days=5, travellers={"adults": 2, "children_count": 1, "children_ages": [9]},
        accommodation_preferences=["parking", "vegetarian breakfast"])


def inp(message=EXCURSION, **changes):
    return RouterInput(**(dict(context=context(), message=message, recent_messages=[],
        candidate_names=[], available_reports=[], current_date=TODAY) | changes))


def proposal(**changes):
    return ConversationProposal(**(dict(execution_type="specialist", actions=["transport"],
        material_context_change=True, intent_quote=EXCURSION,
        updates=[{"field": "places_of_interest", "values": ["Stepantsminda, Georgia"],
                  "quote": "to Stepantsminda, Georgia"}]) | changes))


class LocalAdvisoryRegression(TestCase):
    def test_observed_optional_place_row_is_read_only_advisory(self):
        self.assertTrue(can_research_advisory_transport(proposal(), inp()))

    def test_genuine_material_rows_and_explicit_change_not_downgraded(self):
        p = proposal()
        hard = {"field": "start_date", "values": ["2027-02-15"], "quote": "2027-02-15"}
        self.assertFalse(can_research_advisory_transport(proposal(updates=p.model_dump()["updates"]+[hard]), inp()))
        for message in (EXCURSION+" Also change our budget.", EXCURSION+" Find flights.",
                        EXCURSION+" Departing 2027-02-15."):
            self.assertFalse(can_research_advisory_transport(p, inp(message)))
        self.assertFalse(can_research_advisory_transport(proposal(replace_trip_location=True), inp()))
        self.assertFalse(can_research_advisory_transport(proposal(resume_pending=True), inp()))
        self.assertFalse(can_research_advisory_transport(p, inp(pending_actions=[
            PendingAction(action="transport", required_field="start_date", question="When?", request="travel")])))
        self.assertFalse(can_research_advisory_transport(p, inp(context=TripContext())))

    def test_invalid_or_empty_rows_do_not_get_new_fallback(self):
        for row in (
            {"field": "places_of_interest", "values": ["Batumi"], "quote": "to Stepantsminda, Georgia"},
            {"field": "places_of_interest", "values": ["Stepantsminda"], "quote": "old message"},
            {"field": "places_of_interest", "values": [], "quote": "to Stepantsminda, Georgia"},
            {"field": "places_of_interest", "values": [], "quote": "to Stepantsminda, Georgia", "clear": True},
            {"field": "unknown", "values": ["Stepantsminda"], "quote": "Stepantsminda"},
        ):
            with self.subTest(row=row):
                self.assertFalse(can_research_advisory_transport(proposal(updates=[row]), inp()))
        self.assertFalse(can_research_advisory_transport(proposal(actions=["visa"]), inp()))


class CompactInputsTests(TestCase):
    def test_router_keeps_history_that_carries_meaning(self):
        task = inp(recent_messages=[
            Message(role="user", text="Our hotel is in Tbilisi."),
            Message(role="assistant", text="I've updated the confirmed trip details."),
            Message(role="assistant", text="Which floor would you prefer?"),
        ], candidate_names=["Tbilisi, Georgia"], available_reports=["visa"],
            retry_hint="Correct the exact date")
        data = task.to_crew_inputs()
        reference = json.loads(data["routing_context"])
        self.assertEqual(len(reference["recent_messages"]), 2)
        self.assertEqual(reference["recent_messages"][-1]["text"], "Which floor would you prefer?")
        self.assertEqual(reference["candidate_names"], ["Tbilisi, Georgia"])
        self.assertEqual(reference["available_reports"], ["visa"])
        self.assertEqual(reference["retry_hint"], "Correct the exact date")
        self.assertEqual(reference["pending_actions"], [])
        self.assertEqual(reference["available_live_tools"], [])
        self.assertEqual(data["latest_message"], EXCURSION)
        self.assertEqual(len(task.recent_messages), 3)

    def test_specialist_retains_constraints_and_existing_evidence(self):
        ctx = context()
        ctx.start_date = date(2027, 2, 15)
        ctx.return_date = date(2027, 2, 19)
        ctx.constraints.direct_flights_only = True
        ctx.constraints.max_flight_hours = 4
        ctx.constraints.excluded_countries = ["Oman"]
        ctx.constraints.total_budget = {"amount":"12000", "currency":"AED"}
        task = SpecialistInput(context=ctx, message="Plan it", capability=Capability.ITINERARY,
             previous_findings=[Finding(title="Road",detail="Research result",evidence_ids=["E1"])],
             pending_request="Plan a family trip", research_retry_hint="Call missing tool",
             research_draft="Not evidence")
        payload = json.loads(task.to_crew_inputs()["task_input"])
        self.assertNotIn("capability", payload)
        self.assertEqual(payload["candidate_limit"], 3)
        self.assertEqual(payload["context"]["constraints"], ctx.constraints.model_dump(mode="json"))
        self.assertEqual(payload["context"]["start_date"], "2027-02-15")
        self.assertEqual(payload["context"]["return_date"], "2027-02-19")
        self.assertEqual(payload["previous_findings"][0]["evidence_ids"], ["E1"])
        self.assertEqual(payload["research_retry_hint"], "Call missing tool")
        self.assertEqual(payload["research_draft"], "Not evidence")
        self.assertEqual(payload["pending_request"], "Plan a family trip")
        self.assertNotIn("passport_nationalities", payload["context"])
        self.assertLess(len(task.to_crew_inputs()["task_input"]), len(task.model_dump_json()))

    def test_visa_projection_keeps_travel_documents_not_hotel_preferences(self):
        ctx = context()
        ctx.residence_country = "United Arab Emirates"
        ctx.residence_status = "UAE Golden Visa"
        ctx.passport_nationalities = ["India"]
        ctx.itinerary_pace = "relaxed"
        task = SpecialistInput(context=ctx, message="Check visa", capability=Capability.VISA)
        payload = json.loads(task.to_crew_inputs()["task_input"])["context"]
        self.assertEqual(payload["residence_status"], "UAE Golden Visa")
        self.assertEqual(payload["passport_nationalities"], ["India"])
        self.assertEqual(payload["travellers"]["children_ages"], [9])
        self.assertNotIn("accommodation_preferences", payload)
        self.assertNotIn("itinerary_pace", payload)
        self.assertEqual(ctx.accommodation_preferences, ["parking", "vegetarian breakfast"])

    def test_metrics_keep_lengths_only(self):
        data = safe_metric({"stage":"understand_turn", "input_payload_chars":123,
            "instruction_chars":456, "prompt":"private", "serialized_context":"private"})
        self.assertEqual(data, {"stage":"understand_turn", "input_payload_chars":123,
                               "instruction_chars":456})


@skipUnless(find_spec("crewai"), "Requires project CrewAI installation")
class RuntimeRegression(TestCase):
    def test_observed_optional_delta_skips_repair_and_preserves_context(self):
        from trip_planner.llm import LLMOverrides
        from trip_planner.services.conversation_runtime import ConversationRuntime
        from trip_planner.tasks.chat.router import UnderstandTurnTask
        from trip_planner.models.conversation import RouterDecision, ConversationState
        from trip_planner.services.conversation_policy import prepare_decision
        runtime = ConversationRuntime(LLMOverrides(provider="openai", model="gpt-4o-mini"))
        with patch.object(UnderstandTurnTask, "build_agent"), patch.object(UnderstandTurnTask, "build"), \
             patch.object(runtime, "_execute", return_value=(proposal(), {
                 "token_usage":{"successful_requests":1}})) as execute:
            decision, metric = runtime.interpret(inp())
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(metric["context_advisory_transport"])
        self.assertFalse(decision.material_context_change)
        self.assertFalse(decision.updates)
        self.assertFalse(decision.context_extraction_required)
        self.assertEqual(decision.actions, [Capability.TRANSPORT])
        adapter = RouterDecision(**decision.model_dump(exclude={"material_context_change",
            "context_extraction_required","context_extraction_optional","replace_trip_location"}))
        prepared, _, routing = prepare_decision(ConversationState(context=context()), adapter,
            EXCURSION, TODAY, split=True)
        self.assertEqual(prepared.context, context())
        self.assertFalse(routing["rejected_updates"])