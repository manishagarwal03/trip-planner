"""No provider calls: evidence binding and typed pending discovery replay."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from scripts.check_conversation_reliability import run_probes, state, apply, row
from trip_planner.models.conversation import (
    Capability, CombinedTurnDecision, ContextUpdate, ConversationState,
    Message, PendingAction, RouterDecision,
)
from trip_planner.services.conversation_policy import (
    active_duration_repair, discovery_duration_repair, duration_repair_answer,
    prepare_decision,
)

TODAY = date(2027, 1, 2)
REQUEST = "Recommend three road destinations, with a maximum of five hours of driving."
QUESTION = "What is your maximum driving time (for example, 5 hours)?"


def failed_intent(message=REQUEST):
    return CombinedTurnDecision(execution_type="specialist", actions=["discovery"],
        intent_quote=message, context_extraction_required=True, material_context_change=True,
        updates=[ContextUpdate(field="max_drive_hours", values=["6"], quote="five hours")])


class DurationContractTests(TestCase):
    def test_all_baseline_probes_now_required(self):
        result = run_probes()
        self.assertEqual((result["passed"], result["failed"], result["errors"]), (12, 0, 0))

    def test_equivalent_minutes_and_road_bound(self):
        for message, quote, value in [
            ("We prefer driving our own car, with a maximum journey of 300 minutes.", "300 minutes", "5"),
            ("Recommend destinations within 5 hours of driving.", "5 hours", "300 minutes"),
            ("We can drive for no more than five hours.", "five hours", "5"),
        ]:
            with self.subTest(message=message):
                d, _, r = apply(state(), message, [row("max_drive_hours", [value], quote)], ["discovery"])
                self.assertFalse(r["rejected_updates"])
                self.assertEqual(d.context.max_drive_hours, 5)

    def test_ambiguous_or_unrelated_time_is_not_stored(self):
        for message, quote in [
            ("We have a car. The flight is five hours.", "five hours"),
            ("We could drive five hours or fly three hours.", "five hours"),
            ("Maybe drive for five hours.", "five hours"),
            ("Do not drive five hours.", "five hours"),
            ("Drive five hours or six hours.", "five hours"),
            ("We have a car and spend five hours at the museum.", "five hours"),
            ("We prefer driving. Five hours.", "five hours"),
            ("Drive within five hours. Fly five hours.", "five hours"),
            ("If we drive five hours, recommend somewhere.", "five hours"),
            ("Drive for five hours.", "six hours"),
        ]:
            with self.subTest(message=message):
                d, _, r = apply(state(), message, [row("max_drive_hours", ["5"], quote)], ["discovery"])
                self.assertIsNone(d.context.max_drive_hours)
                self.assertTrue(r["rejected_updates"])

    def test_pending_not_a_blanket_numeric_bypass(self):
        p = PendingAction(action="discovery", required_field="max_drive_hours", question=QUESTION, request=REQUEST)
        for pending, message in [
            ([p], "The flight takes five hours."),
            ([p], "5 hours at the museum"),
            ([p], "not five hours"),
            ([p], "5"),
            ([p, PendingAction(action="hotel", required_field="destination", question="Where?", request="Hotels")], "5 hours"),
        ]:
            with self.subTest(message=message):
                d, resumed, r = apply(state(pending_actions=pending), message,
                    [row("max_drive_hours", ["5"], "five hours" if "five" in message else message)], ["discovery"], True)
                self.assertIsNone(d.context.max_drive_hours)
                self.assertFalse(resumed)
                self.assertTrue(r["rejected_updates"])

    def test_repair_metadata_and_serialization(self):
        s = state()
        p = discovery_duration_repair(failed_intent(), s, REQUEST,
            [{"field":"max_drive_hours","reason":"ValueError"}], [], [])
        self.assertIsNotNone(p)
        self.assertEqual(p.request, REQUEST)
        self.assertTrue(p.context_repair)
        s.pending_actions = [p]
        s.history = [Message(role="user", text=REQUEST), Message(role="assistant", text=QUESTION)]
        s = ConversationState.model_validate_json(s.model_dump_json())
        self.assertEqual(active_duration_repair(s), p)
        for answer in ("5 hours", "five hours", "300 minutes"):
            decision = duration_repair_answer(s, answer)
            self.assertTrue(decision.resume_pending)
            d, resumed, r = prepare_decision(s, RouterDecision.model_validate(
                decision.model_dump(include=set(RouterDecision.model_fields))), answer, TODAY, split=True)
            self.assertEqual(d.context.max_drive_hours, 5)
            self.assertEqual(resumed, [p])
            self.assertFalse(r["rejected_updates"])
            self.assertEqual(d.context.constraints, s.context.constraints)
        self.assertIsNone(duration_repair_answer(s, "Suggest hotels instead"))
        self.assertEqual(duration_repair_answer(s, "0 hours").execution_type, "clarification")
        s.history.append(Message(role="assistant", text="A different question?"))
        self.assertIsNone(duration_repair_answer(s, "5 hours"))

    def test_repair_never_resumes_rolled_back_or_multi_field_change(self):
        rejected = [{"field":"max_drive_hours","reason":"ValueError"}]
        intent = failed_intent()
        for bad_intent, rejects, applied, kept in [
            (intent, rejected + [{"field":"total_budget","reason":"ValueError"}], [], []),
            (intent, rejected, ["total_budget"], []),
            (intent.model_copy(update={"actions":[Capability.DISCOVERY, Capability.HOTEL]}), rejected, [], []),
            (intent.model_copy(update={"replace_trip_location":True}), rejected, [], []),
        ]:
            self.assertIsNone(discovery_duration_repair(bad_intent, state(), REQUEST, rejects, applied, kept))
        self.assertIsNone(discovery_duration_repair(intent, state(), "Other request", rejected, [], []))


@skipUnless(find_spec("crewai"), "CrewAI runtime not installed")
class FlowRepairTests(TestCase):
    def make_chat(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.discovery import DiscoveryReport, DiscoveryOption
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession

        class Runtime:
            def __init__(self):
                self.interpretations = []
                self.researches = []

            def interpret(self, task_input):
                self.interpretations.append(task_input.message)
                if task_input.message == REQUEST:
                    return failed_intent(), {"stage":"understand_turn"}
                return RouterDecision(execution_type="direct_reply", reply="Understood."), {"stage":"understand_turn"}

            def research(self, action, task_input):
                self.researches.append((action, task_input))
                return DiscoveryReport(candidates=[DiscoveryOption(city_or_region="Kabini",
                    country="India", rationale="Family nature trip", estimated_drive_hours=4.5)]), ResearchSession(
                    "chat_discovery","test",ResearchBudget()), {"stage":"chat_discovery"}

        runtime = Runtime()
        chat = TripConversation(runtime, current_date=TODAY)
        chat.state = state()
        return chat, runtime

    def test_blocked_request_survives_serialization_and_resumes_once(self):
        chat, runtime = self.make_chat()
        first = chat.ask(REQUEST)
        self.assertFalse(first.actions)
        self.assertIn(QUESTION, first.reply)
        self.assertEqual(len(chat.state.pending_actions), 1)
        self.assertEqual(runtime.researches, [])
        self.assertEqual(chat.state.context.origin, "Bengaluru")
        chat.state = ConversationState.model_validate_json(chat.state.model_dump_json())
        invalid = chat.ask("0 hours")
        self.assertIn(QUESTION, invalid.reply)
        self.assertEqual(len(chat.state.pending_actions), 1)
        second = chat.ask("five hours")
        self.assertEqual(second.actions, [Capability.DISCOVERY])
        self.assertEqual(chat.state.context.max_drive_hours, 5)
        self.assertFalse(chat.state.pending_actions)
        self.assertEqual(runtime.interpretations, [REQUEST])
        self.assertEqual(len(runtime.researches), 1)
        self.assertEqual(runtime.researches[0][1].pending_request, REQUEST)
        chat.ask("five hours")
        self.assertEqual(len(runtime.researches), 1)

    def test_unrelated_turn_expires_repair(self):
        chat, runtime = self.make_chat()
        chat.ask(REQUEST)
        chat.ask("Tell me something else.")
        self.assertFalse(chat.state.pending_actions)
        chat.ask("5 hours")
        self.assertFalse(runtime.researches)
        self.assertIsNone(chat.state.context.max_drive_hours)