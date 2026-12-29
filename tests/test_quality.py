"""Targeted regressions for H4D.1, no live provider dependencies."""
from datetime import date
from types import SimpleNamespace
from unittest import TestCase

from trip_planner.models.conversation import (Capability, ConversationState,
    ContextUpdate, RouterDecision, TripContext)
from trip_planner.services.conversation_policy import prepare_decision, blocking_context_rejections
from trip_planner.services.conversation import validate_discovery
from trip_planner.models.discovery import DiscoveryOption, DiscoveryReport
from trip_planner.models.research import ResearchBudget
from trip_planner.services.research import ResearchSession


def decide(message, fields, state=None, pre_rejected=()):
    proposal = RouterDecision(execution_type="specialist", actions=["discovery"], intent_quote=message,
        updates=[ContextUpdate(field=f, values=[v], quote=q) for f,v,q in fields])
    return prepare_decision(state or ConversationState(), proposal, message, date.today(),
                            split=True, pre_rejected=pre_rejected)


class H4D1Tests(TestCase):
    def test_inferred_party_size_does_not_block_international(self):
        message = "Five-day family vacation from Dubai for two adults and a nine-year-old child."
        fields = [("party_size", "3","two adults and a nine-year-old child"),
                  ("adults","2","two adults"),("children_count","1","a nine-year-old child"),
                  ("origin","Dubai","from Dubai")]
        d, _, info = decide(message, fields)
        self.assertEqual(d.context.party_size,3)
        self.assertEqual(d.context.travellers.children_count,1)
        self.assertFalse(info["rejected_updates"])
        self.assertEqual(d.actions,[Capability.DISCOVERY])

    def test_rejected_total_with_valid_counts_recovered(self):
        msg = "Vacation from Dubai for two adults and one child."
        d, _, info = decide(msg,[("origin","Dubai","from Dubai"),("adults","2","two adults"),
                                 ("children_count","1","one child")],
                            pre_rejected=[{"field":"party_size","reason":"ungrounded_quote"}])
        self.assertEqual(d.context.party_size,3)
        self.assertFalse(info["rejected_updates"])

    def test_literal_conflicting_total_rejected(self):
        msg = "Family of four, two adults and one child."
        d, _, info = decide(msg,[("party_size","4","Family of four"),("adults","2","two adults"),
                                  ("children_count","1","one child")])
        self.assertIn("conflicting_party_size", [r["reason"] for r in info["rejected_updates"]])
        intent = SimpleNamespace(execution_type="specialist", actions=[Capability.DISCOVERY],
            replace_trip_location=False,resume_pending=False,material_context_change=True)
        self.assertTrue(blocking_context_rejections(intent,TripContext(),info["rejected_updates"],proposed_context=d.context))

    def test_total_alone_never_infers_passenger_counts(self):
        d, _, info = decide("Family of three.",[("party_size","3","Family of three")])
        self.assertEqual(d.context.party_size,3)
        self.assertIsNone(d.context.travellers)
        self.assertFalse(info["rejected_updates"])

    def test_explicit_origin_qualifier_recovered_and_filter_enforced(self):
        for wording in ["from Bengaluru in India", "from Bengaluru, India"]:
            msg = f"Domestic vacation {wording} for four days."
            d, _, info = decide(msg,[("origin","Bengaluru","Bengaluru"),("travel_scope","domestic","Domestic vacation")])
            self.assertEqual(d.context.origin_country,"India")
            self.assertIn("origin_country",info["applied_fields"])
            report = DiscoveryReport(candidates=[DiscoveryOption(city_or_region="Mysuru",country="India",rationale="Nature"),
                DiscoveryOption(city_or_region="Kathmandu",country="Nepal",rationale="Nature")])
            result = validate_discovery(report,d.context,ResearchSession("discovery","fixture",ResearchBudget()))
            self.assertEqual([c.country for c in result.candidates],["India"])

    def test_no_city_country_guess_or_unrelated_destination(self):
        for msg in ["Domestic vacation from Bengaluru.", "Travel from Bengaluru to Nepal.", "Travel from Bengaluru, excluding India."]:
            d, _, _ = decide(msg,[("origin","Bengaluru","Bengaluru")])
            self.assertIsNone(d.context.origin_country)

    def test_qualifier_recovers_rejected_country_row(self):
        msg = "Domestic vacation from Bengaluru in India."
        d, _, diagnostics = decide(msg,[("origin","Bengaluru","from Bengaluru"),
                                        ("travel_scope","domestic","Domestic vacation")],
                                   pre_rejected=[{"field":"origin_country","reason":"ungrounded_quote"}])
        self.assertEqual(d.context.origin_country,"India")
        self.assertFalse(diagnostics["rejected_updates"])