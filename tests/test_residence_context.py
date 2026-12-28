"""Regression coverage of grounded residence-document wording; no provider calls."""
from datetime import date
from unittest import TestCase

from trip_planner.models.conversation import ConversationProposal, ConversationState, TripContext
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.structured_output import validate_context_rows, combined_decision

class ResidenceContextTests(TestCase):
    def prepare(self, value, quote, message=None, field="residence_status"):
        message = message or f"Research visa requirements. We hold {quote}."
        ctx = TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia")
        proposal = ConversationProposal(
            execution_type="specialist", actions=["visa"],
            intent_quote="Research visa requirements",
            material_context_change=True,
            updates=[{"field": field, "values": [value], "quote": quote}],
        )
        valid, rejected = validate_context_rows(proposal, message, context=ctx)
        decision = combined_decision(proposal, ctx, validated=valid, rejected=rejected)
        prepared, _, routing = prepare_decision(
            ConversationState(context=ctx), decision, message, date(2026, 12, 28),
            split=True, pre_rejected=rejected,
        )
        return prepared.context, routing

    def test_document_number_equivalence(self):
        for value, quote in (
            ("UAE Golden Visa", "UAE Golden Visas"),
            ("UAE Golden Visas", "UAE Golden Visa"),
            ("residence permit", "residence permits"),
            ("residence cards", "residence card"),
            ("UAE Golden Visas", "UAE Golden Visas"),
        ):
            with self.subTest(value=value, quote=quote):
                ctx, routing = self.prepare(value, quote)
                self.assertEqual(ctx.residence_status, value)
                self.assertIn("residence_status", routing["applied_fields"])
                self.assertFalse(routing["rejected_updates"])

    def test_unsupported_statuses_rejected(self):
        for value, quote in (
            ("UAE Golden Visa", "UAE tourist visas"),
            ("UAE Golden Visa", "Qatar Golden Visas"),
            ("UAE permanent residence permit", "UAE residence permits"),
            ("UAE Golden Visa", "UAE Golden VisasExtra"),
            ("UAE Golden Visa", "no UAE Golden Visas"),
            ("UAE Golden Visa", "expired UAE Golden Visas"),
            ("UAE Golden Visa", "maybe UAE Golden Visas"),
        ):
            with self.subTest(value=value, quote=quote):
                ctx, routing = self.prepare(value, quote)
                self.assertIsNone(ctx.residence_status)
                self.assertTrue(routing["rejected_updates"])

    def test_quote_must_exist_in_current_message(self):
        ctx, routing = self.prepare("UAE Golden Visa", "UAE Golden Visas",
                                    "Research visa requirements.")
        self.assertIsNone(ctx.residence_status)
        self.assertTrue(routing["rejected_updates"])

    def test_other_fields_do_not_get_plural_matching(self):
        ctx, routing = self.prepare("UAE Golden Visa", "UAE Golden Visas",
                                    field="residence_country")
        self.assertIsNone(ctx.residence_country)
        self.assertTrue(routing["rejected_updates"])

    def test_full_visa_delta_is_grounded_and_applied(self):
        message = ("Research the tourist visa and entry rules for our trip to Georgia. "
                   "All travellers hold passports from India and live in the United Arab Emirates "
                   "with UAE Golden Visas. Use official immigration or embassy sources "
                   "and explain any conditions or facts we still need to confirm.")
        ctx = TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia")
        proposal = ConversationProposal(
            execution_type="specialist", actions=["visa"],
            intent_quote="Research the tourist visa and entry rules",
            material_context_change=True,
            updates=[
                {"field": "passport_nationalities", "values": ["Indian"],
                 "quote": "All travellers hold passports from India"},
                {"field": "residence_country", "values": ["United Arab Emirates"],
                 "quote": "live in the United Arab Emirates"},
                {"field": "residence_status", "values": ["UAE Golden Visa"],
                 "quote": "with UAE Golden Visas"},
            ],
        )
        valid, rejected = validate_context_rows(proposal, message, context=ctx)
        decision = combined_decision(proposal, ctx, validated=valid, rejected=rejected)
        prepared, _, routing = prepare_decision(
            ConversationState(context=ctx), decision, message, date(2026, 12, 28),
            split=True, pre_rejected=rejected,
        )
        self.assertFalse(routing["rejected_updates"])
        self.assertEqual(prepared.context.residence_status, "UAE Golden Visa")
        self.assertEqual(prepared.context.residence_country, "United Arab Emirates")
        self.assertEqual(prepared.context.passport_nationalities, ["Indian"])
        self.assertEqual(set(routing["applied_fields"]), {
            "passport_nationalities", "residence_country", "residence_status"})
