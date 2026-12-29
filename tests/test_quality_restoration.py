"""Reproduce H4B validation failures using synthetic logged proposal shapes."""
from datetime import date
from unittest import TestCase

from trip_planner.models.conversation import (
    ConversationProposal, ConversationState, RouterDecision, TripContext,
    Capability, DiscoveryReport, DiscoveryOption,
)
from trip_planner.services.conversation_policy import prepare_decision, blocking_context_rejections
from trip_planner.services.structured_output import combined_decision, validate_context_rows
from trip_planner.services.conversation import resolve_route

TODAY = date(2026, 12, 28)


def row(field, value, quote):
    return {"field": field, "values": value if isinstance(value, list) else [value], "quote": quote}


def resolve(state, proposal, message):
    validated, rejections = validate_context_rows(proposal, message, context=state.context)
    intent = combined_decision(proposal, state.context, validated=validated, rejected=rejections,
                               pending_actions=state.pending_actions)
    adapter = RouterDecision(**intent.model_dump(exclude={
        "context_extraction_required", "context_extraction_optional",
        "material_context_change", "replace_trip_location"}))
    decision, _, routing = prepare_decision(state, adapter, message, TODAY, split=True,
                                            pre_rejected=rejections)
    return intent, decision, routing["rejected_updates"]


class QualityRestorationHotfixTests(TestCase):
    def test_ungrounded_note_cannot_cancel_correct_international_discovery(self):
        msg = ("I want a five-day family vacation from Dubai for two adults and a nine-year-old child. "
               "Suggest three international destinations with nonstop flights of no more than four hours in either direction. "
               "Exclude UAE, Oman, Saudi Arabia, Bahrain, Qatar and Kuwait.")
        p = ConversationProposal(execution_type="specialist", actions=["discovery"], intent_quote=msg,
            material_context_change=True, updates=[
                row("origin", "Dubai", "from Dubai"),
                row("duration_days", "5", "five-day"),
                row("adults", "2", "two adults"),
                row("children_count", "1", "a nine-year-old child"),
                row("children_ages", "9", "nine-year-old"),
                row("max_flight_hours", "4", "no more than four hours in either direction"),
                row("direct_flights_only", "true", "nonstop flights"),
                row("excluded_countries", ["UAE", "Oman", "Saudi Arabia", "Bahrain", "Qatar", "Kuwait"],
                    "Exclude UAE, Oman, Saudi Arabia, Bahrain, Qatar and Kuwait"),
                row("notes", "family of three", "family of three"),
            ])
        state = ConversationState()
        intent, decision, rejected = resolve(state, p, msg)
        self.assertEqual(rejected, [{"field": "notes", "reason": "ungrounded_quote"}])
        self.assertFalse(blocking_context_rejections(intent, state.context, rejected,
                                                    proposed_context=decision.context))
        self.assertEqual(decision.context.origin, "Dubai")
        self.assertEqual(decision.context.travellers.children_ages, [9])
        self.assertEqual(decision.context.constraints.max_flight_hours, 4)
        self.assertTrue(decision.context.constraints.direct_flights_only)
        self.assertEqual(len(decision.context.constraints.excluded_countries), 6)
        self.assertFalse(decision.context.notes)
        self.assertEqual(resolve_route(decision)[0], [Capability.DISCOVERY])

    def test_visa_destination_retained_without_accepting_inferred_residence(self):
        msg = "I live in Dubai and want to visit Georgia for five days. Do I need a visa?"
        state = ConversationState()
        p = ConversationProposal(execution_type="specialist", actions=["visa"],
            intent_quote="Do I need a visa?", material_context_change=True, updates=[
                row("residence_country", "United Arab Emirates", "I live in Dubai"),
                row("destination", "Georgia", "visit Georgia"),
                row("duration_days", "5", "for five days"),
            ])
        intent, decision, rejected = resolve(state, p, msg)
        self.assertEqual(rejected[0]["field"], "residence_country")
        self.assertFalse(blocking_context_rejections(intent, state.context, rejected,
                                                    proposed_context=decision.context))
        self.assertEqual(decision.context.destination, "Georgia")
        self.assertIsNone(decision.context.residence_country)
        accepted, pending = resolve_route(decision, msg)
        self.assertFalse(accepted)
        self.assertEqual(pending[0].required_field, "passport_nationalities")
        state.context, state.pending_actions = decision.context, pending
        followup = "All three travellers hold Indian passports and valid UAE Golden Visas."
        p2 = ConversationProposal(execution_type="specialist", actions=["visa"],
            intent_quote=followup, material_context_change=True, updates=[
                row("passport_nationalities", "Indian", "Indian passports"),
                row("residence_country", "UAE", "valid UAE Golden Visas"),
                row("residence_status", "Golden Visa", "valid UAE Golden Visas"),
            ])
        _, final, rejected = resolve(state, p2, followup)
        self.assertFalse(rejected)
        self.assertEqual(final.context.destination, "Georgia")
        self.assertEqual(final.context.passport_nationalities, ["Indian"])
        self.assertEqual(resolve_route(final)[0], [Capability.VISA])

    def test_visa_with_nationality_cannot_bypass_rejected_residence_change(self):
        ctx = TripContext(destination="Georgia", passport_nationalities=["Indian"])
        p = ConversationProposal(execution_type="specialist", actions=["visa"],
                                 material_context_change=True, intent_quote="Check eligibility")
        self.assertTrue(blocking_context_rejections(p, ctx,
            [{"field": "residence_country", "reason": "ValueError"}], proposed_context=ctx))

    def test_comparison_with_only_imagined_notes_does_not_require_context_change(self):
        msg = "Which of these would be best for our family and why?"
        ctx = TripContext(origin="Dubai", constraints={"max_flight_hours": 4, "direct_flights_only": True})
        p = ConversationProposal(execution_type="specialist", actions=["discovery"],
            compare_previous_candidates=True, candidate_limit=1, intent_quote=msg, updates=[
                row("notes", "family of three", "family of three"),
                row("direct_flights_only", "true", "nonstop flights"),
                row("max_flight_hours", "4", "no more than four hours in either direction"),
            ])
        intent, decision, rejected = resolve(ConversationState(context=ctx), p, msg)
        self.assertFalse(intent.context_extraction_required)
        self.assertTrue(intent.compare_previous_candidates)
        self.assertEqual(decision.context, ctx)
        self.assertEqual(rejected, [{"field": "notes", "reason": "ungrounded_quote"}])
        self.assertEqual(resolve_route(decision)[0], [Capability.DISCOVERY])

    def test_rejected_hard_constraint_remains_blocking(self):
        p = ConversationProposal(execution_type="specialist", actions=["discovery"],
            intent_quote="Find trips", material_context_change=True)
        ctx = TripContext(origin="Dubai")
        self.assertTrue(blocking_context_rejections(p, ctx,
            [{"field": "max_flight_hours", "reason": "ungrounded_quote"}]))
        self.assertTrue(blocking_context_rejections(p, ctx,
            [{"field": "excluded_countries", "reason": "ValueError"}]))
        self.assertTrue(blocking_context_rejections(p, TripContext(notes=["domestic only"]),
            [{"field": "notes", "reason": "ungrounded_quote"}]))