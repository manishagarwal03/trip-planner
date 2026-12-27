import unittest

from trip_planner.models.conversation import (
    Capability, ConversationState, DiscoveryOption, DiscoveryReport,
    Finding, SpecialistReport, TripContext, TurnDecision,
)
from trip_planner.models.research import ResearchBudget
from trip_planner.models.trip import TripConstraints
from trip_planner.services.conversation import (
    apply_context, resolve_actions, validate_discovery, validate_report,
    supporting_findings, render_discovery,
)
from trip_planner.services.research import ResearchSession


def decision(actions, **context):
    return TurnDecision(context=TripContext(**context), actions=actions)


def session():
    return ResearchSession("chat_discovery", "Dubai", ResearchBudget())


def evidence(s):
    return s.record("search", {
        "status": "ok", "provider": "tavily", "retrieved_at": "2026-12-27",
        "results": [{"url": "https://example.com/route", "title": "Example", "content": "route"}],
    })["results"][0]["evidence_id"]


class ConversationTests(unittest.TestCase):
    def test_direct_turn(self):
        self.assertEqual(resolve_actions(decision([])), ([], []))

    def test_discovery_requires_origin_only(self):
        self.assertEqual(resolve_actions(decision([Capability.DISCOVERY], origin="Dubai")),
                         ([Capability.DISCOVERY], []))
        actions, questions = resolve_actions(decision([Capability.DISCOVERY]))
        self.assertFalse(actions)
        self.assertTrue(questions)

    def test_hotel_is_independent(self):
        self.assertEqual(resolve_actions(decision([Capability.HOTEL], destination="Tbilisi")),
                         ([Capability.HOTEL], []))

    def test_visa_requires_nationality(self):
        actions, questions = resolve_actions(decision([Capability.VISA],
            destination="Georgia", residence_country="UAE"))
        self.assertFalse(actions)
        self.assertIn("passport", questions[0].lower())

    def test_full_plan_progressive(self):
        actions, _ = resolve_actions(decision([Capability.COMPLETE], origin="Dubai"))
        self.assertEqual(actions, [Capability.DISCOVERY])
        actions, questions = resolve_actions(decision([Capability.COMPLETE],
            origin="Dubai", destination="Georgia", duration_days=5))
        self.assertEqual(actions, [Capability.TRANSPORT, Capability.HOTEL, Capability.ITINERARY])
        self.assertTrue(questions)

    def test_context_change_invalidates(self):
        state = ConversationState(context=TripContext(destination="Georgia"))
        state.reports["hotel"] = SpecialistReport(findings=[Finding(title="Hotel", detail="Area")])
        apply_context(state, TripContext(destination="Georgia"))
        self.assertIn("hotel", state.reports)
        apply_context(state, TripContext(destination="Armenia"))
        self.assertFalse(state.reports)

    def test_discovery_filters_known_conflicts_and_marks_unknown(self):
        s = session()
        ref = evidence(s)
        ctx = TripContext(origin="Dubai", constraints=TripConstraints(
            excluded_countries=["Oman"], max_flight_hours=4, direct_flights_only=True))
        def option(city, country, hours, nonstop, ids):
            return DiscoveryOption(city_or_region=city, country=country, rationale="Nature",
                estimated_max_flight_hours=hours, nonstop=nonstop,
                duration_evidence_ids=ids, nonstop_evidence_ids=ids)
        report = DiscoveryReport(candidates=[
            option("Muscat", "Oman", 1, True, [ref]),
            option("Distant", "Example", 5, True, [ref]),
            option("Tbilisi", "Georgia", 3.5, True, ["fake"]),
            option("Tbilisi", "Georgia", 3.5, True, [ref]),
            option("Yerevan", "Armenia", 3, True, [ref]),
        ])
        clean = validate_discovery(report, ctx, s)
        self.assertEqual([c.city_or_region for c in clean.candidates], ["Tbilisi", "Yerevan"])
        self.assertIsNone(clean.candidates[0].estimated_max_flight_hours)
        self.assertIn("not a confirmed match", render_discovery(clean, ctx))

    def test_report_ref_validation(self):
        s = session()
        ref = evidence(s)
        report = SpecialistReport(findings=[Finding(title="Route", detail="Estimate",
                                                        evidence_ids=[ref, "fake"])])
        clean = validate_report(report, s)
        self.assertEqual(clean.findings[0].evidence_ids, [ref])

    def test_only_itinerary_receives_previous_findings(self):
        state = ConversationState(reports={"hotel": SpecialistReport(
            findings=[Finding(title="Area", detail="Central")])})
        self.assertFalse(supporting_findings(state, Capability.VISA))
        self.assertEqual(supporting_findings(state, Capability.ITINERARY)[0].title, "Area")

    def test_excluded_destination_not_researched(self):
        actions, questions = resolve_actions(decision([Capability.HOTEL],
            destination="Muscat", destination_country="Oman",
            constraints=TripConstraints(excluded_countries=["Oman"])))
        self.assertFalse(actions)
        self.assertTrue(questions)