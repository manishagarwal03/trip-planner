"""Domain contracts, provenance and rendering without CrewAI or live APIs."""
import unittest

from trip_planner.models.common import Money
from trip_planner.models.conversation import Capability, ConversationState, TripContext
from trip_planner.models.discovery import DestinationCandidate, DiscoveryOption, DiscoveryReport
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.models.research import ResearchBudget
from trip_planner.models.specialist import Finding, SpecialistReport
from trip_planner.models.transportation import (
    TransportationOption, TransportationReport, RegionalJourney,
)
from trip_planner.models.visa import EntryRequirement, VisaResearchReport
from trip_planner.services.conversation import (
    validate_report, render_report, report_findings, supporting_findings,
)
from trip_planner.services.research import ResearchSession


def session():
    return ResearchSession("test", "Georgia", ResearchBudget())


def record(s, kind="search", url="https://example.com"):
    return s.record(kind, {
        "status": "ok", "provider": "tavily", "retrieved_at": "test",
        "results": [{"url": url, "content": "fixture"}],
    })["results"][0]["evidence_id"]


def hotel(**kwargs):
    return HotelOption(name="Example Hotel", location="Central",
                       rationale="Family base", **kwargs)


def entry(**kwargs):
    return EntryRequirement(destination_country="Georgia",
                            passport_nationality="India", **kwargs)


class TypedReportTests(unittest.TestCase):
    def test_all_concrete_reports_survive_state_roundtrip(self):
        reports = {
            "hotel": HotelResearchReport(hotels=[hotel(parking_available=True)]),
            "transport": TransportationReport(regional_journeys=[
                RegionalJourney(origin="A", destination="B", recommended_mode="self_drive",
                                estimated_distance_km=152)]),
            "visa": VisaResearchReport(entry_requirements=[entry()]),
            "itinerary": ItineraryReport(days=[ItineraryDay(day=1, title="Arrival")]),
            "discovery": DiscoveryReport(candidates=[DiscoveryOption(
                city_or_region="Tbilisi", country="Georgia", rationale="Nature")]),
            "generic": SpecialistReport(findings=[Finding(title="Question", detail="Answer")]),
        }
        state = ConversationState(reports=reports)
        restored = ConversationState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored, state)
        for key, report in reports.items():
            self.assertIs(type(restored.reports[key]), type(report))
        self.assertTrue(restored.reports["hotel"].hotels[0].parking_available)
        self.assertEqual(restored.reports["transport"].regional_journeys[0].estimated_distance_km, 152)

    def test_discovery_reuses_original_candidate_and_compatibility_alias(self):
        candidate = DiscoveryOption(city_or_region="Tbilisi", country="Georgia",
            rationale="Nature", relevant_experiences=["Mountains"])
        self.assertIsInstance(candidate, DestinationCandidate)
        self.assertEqual(candidate.rationale, "Nature")
        self.assertEqual(candidate.model_dump()["suitability_rationale"], "Nature")
        self.assertEqual(DiscoveryOption.model_validate(candidate.model_dump()), candidate)

    def test_generic_question_has_no_required_domain_data(self):
        for cls in (HotelResearchReport, TransportationReport,
                    VisaResearchReport, ItineraryReport):
            report = cls(findings=[Finding(title="General question", detail="Answer")])
            self.assertEqual(len(report_findings(report)), 1)
            self.assertEqual(report_findings(report)[0].title, "General question")

    def test_hotel_removes_unsupported_price_and_amenity_claims(self):
        report = HotelResearchReport(hotels=[hotel(
            parking_available=True, amenities=["Pool"],
            estimated_nightly_price=Money(amount=100, currency="AED"),
            price_basis="one room", price_evidence_ids=["invented"],
            evidence_ids=["invented"])])
        validate_report(report, session())
        option = report.hotels[0]
        self.assertIsNone(option.estimated_nightly_price)
        self.assertIsNone(option.parking_available)
        self.assertFalse(option.amenities)
        self.assertFalse(option.evidence_ids)
        self.assertIn("Unverified suggestion", render_report(Capability.HOTEL, report))

    def test_hotel_preserves_sourced_price_and_projects_to_itinerary(self):
        s = session()
        ref = record(s)
        report = HotelResearchReport(hotels=[hotel(
            parking_available=True, estimated_nightly_price=Money(amount=100, currency="AED"),
            price_basis="one room", price_evidence_ids=[ref], evidence_ids=[ref, "fake"])])
        validate_report(report, s)
        state = ConversationState(reports={"hotel": report})
        previous = supporting_findings(state, Capability.ITINERARY)
        self.assertEqual(previous[0].evidence_ids, [ref])
        self.assertIn("AED 100", previous[0].detail)
        self.assertIn("Example Hotel", render_report(Capability.HOTEL, report))
        self.assertFalse(supporting_findings(state, Capability.VISA))

    def test_primary_transport_claims_need_specific_evidence(self):
        s = session()
        ref = record(s)
        option = TransportationOption(
            mode="flight", departure_hub="Dubai", arrival_hub="Tbilisi",
            description="Potential flight", convenience="high",
            nonstop=True, estimated_max_flight_segment_hours=3,
            estimated_outbound_hours=3, evidence_ids=[ref],
            nonstop_evidence_ids=["fake"], flight_duration_evidence_ids=[ref])
        report = validate_report(TransportationReport(primary_options=[option]), s)
        self.assertIsNone(report.primary_options[0].nonstop)
        self.assertEqual(report.primary_options[0].estimated_max_flight_segment_hours, 3)
        self.assertIn("Longest flight segment estimate: 3h", render_report(Capability.TRANSPORT, report))

    def test_visa_rejects_search_only_evidence_in_all_fields(self):
        s = session()
        ref = record(s)
        report = VisaResearchReport(
            entry_requirements=[entry(status="visa_free", evidence_ids=[ref])],
            additional_documents=[Finding(title="Document", detail="Example", evidence_ids=[ref])],
            findings=[Finding(title="Rule", detail="Example", evidence_ids=[ref])])
        validate_report(report, s)
        self.assertFalse(report.entry_requirements)
        self.assertFalse(report.additional_documents)
        self.assertFalse(report.findings)
        self.assertIn("eligibility remains unresolved", render_report(Capability.VISA, report))

    def test_visa_accepts_extracted_provenance_not_fake_ids(self):
        s = session()
        record(s, url="https://uae.mfa.gov.ge/en/visa-information")
        ref = record(s, "extract", url="https://uae.mfa.gov.ge/en/visa-information")
        report = VisaResearchReport(entry_requirements=[
            entry(status="unresolved", evidence_ids=[ref, "fake"])])
        validate_report(report, s)
        self.assertEqual(report.entry_requirements[0].evidence_ids, [ref])
        self.assertIn("Preliminary status: unresolved", render_report(Capability.VISA, report))

    def test_itinerary_deduplicates_orders_and_bounds_days(self):
        report = ItineraryReport(days=[
            ItineraryDay(day=3, title="Outside request"),
            ItineraryDay(day=2, title="Explore", evidence_ids=["fake"]),
            ItineraryDay(day=1, title="Arrival", evidence_ids=["prior"]),
            ItineraryDay(day=2, title="Duplicate")])
        validate_report(report, session(), {"prior"}, TripContext(duration_days=2))
        self.assertEqual([day.day for day in report.days], [1, 2])
        self.assertEqual(report.days[0].evidence_ids, ["prior"])
        self.assertFalse(report.days[1].evidence_ids)
        self.assertIn("Day 1: Arrival", render_report(Capability.ITINERARY, report))

    def test_output_models_generate_schemas(self):
        for cls in (DiscoveryReport, TransportationReport, HotelResearchReport,
                    VisaResearchReport, ItineraryReport, ConversationState):
            self.assertIn("properties", cls.model_json_schema())


if __name__ == "__main__":
    unittest.main()