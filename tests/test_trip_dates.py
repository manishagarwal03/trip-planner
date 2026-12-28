"""Date and benchmark regressions without real provider calls."""
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import json

from pydantic import ValidationError
from scripts.benchmark_agent_tools import build_messages, run
from trip_planner.models.conversation import (
    ConversationProposal, ConversationState, RouterDecision, TripContext,
    SpecialistInput, TurnResult,
)
from trip_planner.models.specialist import SpecialistReport
from trip_planner.services.conversation import apply_context
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.lookup_policy import validate_lookup, LookupClarification
from trip_planner.services.structured_output import validate_context_rows, combined_decision

TODAY = date(2026, 12, 28)
START = date(2027, 2, 15)
END = date(2027, 2, 19)


def row(field, value, quote):
    return {"field": field, "values": [value], "quote": quote}


def decide(message, rows, ctx=None):
    ctx = ctx if ctx is not None else TripContext()
    proposal = ConversationProposal(execution_type="specialist",
        actions=["itinerary"], intent_quote=message,
        material_context_change=True, updates=rows)
    valid, rejected = validate_context_rows(proposal, message, context=ctx)
    combined = combined_decision(proposal, ctx, validated=valid, rejected=rejected)
    return prepare_decision(ConversationState(context=ctx), combined,
                            message, TODAY, split=True, pre_rejected=rejected)


class DateTests(TestCase):
    def test_observed_range_repair(self):
        msg = "Create an itinerary departing 2027-02-15 and returning 2027-02-19"
        decision, _, diag = decide(msg, [
            row("start_date", str(START), "departing 2027-02-15"),
            row("travel_window", f"{START} to {END}", "returning 2027-02-19"),
        ])
        self.assertEqual(decision.context.start_date, START)
        self.assertEqual(decision.context.return_date, END)
        self.assertIsNone(decision.context.travel_window)
        self.assertEqual(diag["rejected_updates"], [])
        task = SpecialistInput(context=decision.context, message="plan")
        self.assertEqual(task.context.model_dump(mode="json")["return_date"], str(END))

    def test_invalid_range_does_not_invent_departure(self):
        msg = "Returning 2027-02-19"
        d, _, diag = decide(msg, [row("travel_window", f"{START} to {END}", msg)])
        self.assertIsNone(d.context.start_date)
        self.assertIsNone(d.context.return_date)
        self.assertTrue(diag["rejected_updates"])

    def test_new_dates_applied_atomically(self):
        ctx = TripContext(start_date=START, return_date=END)
        msg = "Change to departing 2027-03-15 and returning 2027-03-19"
        d, _, diag = decide(msg, [
            row("start_date", "2027-03-15", "departing 2027-03-15"),
            row("return_date", "2027-03-19", "returning 2027-03-19")], ctx)
        self.assertEqual(d.context.start_date, date(2027, 3, 15))
        self.assertEqual(d.context.return_date, date(2027, 3, 19))
        self.assertEqual(diag["rejected_updates"], [])

    def test_invalid_pair_leaves_both_original_dates(self):
        ctx = TripContext(start_date=START, return_date=END)
        msg = "Departing 2027-03-15 and returning 2027-03-10"
        d, _, diag = decide(msg, [
            row("start_date", "2027-03-15", "Departing 2027-03-15"),
            row("return_date", "2027-03-10", "returning 2027-03-10")], ctx)
        self.assertEqual(d.context, ctx)
        self.assertEqual(len(diag["rejected_updates"]), 2)
        with self.assertRaises(ValidationError):
            TripContext(start_date=END, return_date=START)

    def test_date_role_mismatch_rejected(self):
        d, _, diag = decide("Returning 2027-02-19", [
            row("start_date", str(END), "Returning 2027-02-19")])
        self.assertIsNone(d.context.start_date)
        self.assertTrue(diag["rejected_updates"])

    def test_return_date_change_invalidates_dependent_reports(self):
        state = ConversationState(context=TripContext(start_date=START, return_date=END),
            reports={"itinerary": SpecialistReport(), "transport": SpecialistReport()})
        self.assertEqual(set(apply_context(state,
            TripContext(start_date=START, return_date=END + timedelta(days=1)))),
            {"itinerary", "transport"})

    def test_flights_use_confirmed_return_and_reject_stale_dates(self):
        start = date.today() + timedelta(days=90)
        end = start + timedelta(days=4)
        ctx = TripContext(start_date=start, return_date=end,
                           travellers={"adults": 2, "children_count": 1})
        state = ConversationState(context=ctx)
        msg = "Show round-trip flights DXB to TBS for our confirmed dates."
        args = {"origin": "DXB", "destination": "TBS", "departure_date": str(start),
                "return_date": str(end), "trip_type": "round_trip", "adults": 2, "children": 1}
        def proposal(a):
            return RouterDecision(execution_type="tool", tool_name="flights",
                tool_arguments=json.dumps(a), intent_quote=msg, actions=["transport"],
                response_mode="direct_render")
        self.assertEqual(validate_lookup(proposal(args), state, msg, ["flights"]).params.return_date, end)
        for changed in ({"return_date": str(end + timedelta(days=1))},
                        {"return_date": None, "trip_type": "one_way"}):
            with self.assertRaises(LookupClarification):
                validate_lookup(proposal(args | changed), state, msg, ["flights"])


class BenchmarkTests(TestCase):
    def test_optional_visa_turn(self):
        messages = build_messages(START, END, include_visa=True)
        self.assertEqual(len(messages), 5)
        self.assertEqual(messages[-1][1:], ("visa", ("search", "extract")))

    def test_replies_not_stored_and_visa_tool_checks(self):
        class Chat:
            direct_lookups = SimpleNamespace(metrics=lambda: {})
            def ask(self, message):
                return TurnResult(actions=["visa"], reply="PRIVATE_RESULT",
                    metrics=[{"stage": "chat_visa", "tool_calls": {"search": 1}}])
        with TemporaryDirectory() as d:
            artifact = Path(d) / "test.json"
            summary = run(Chat(), [("visa", "visa", ("search", "extract"))], artifact)
            self.assertEqual(summary["failures"], 1)
            self.assertIn("missing_agent_extract", artifact.read_text())
            self.assertNotIn("PRIVATE_RESULT", artifact.read_text())