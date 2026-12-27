import unittest

from trip_planner.models.discovery import DestinationCandidate, DestinationDiscoveryResult
from trip_planner.models.research import ResearchBudget
from trip_planner.models.transportation import (
    PrimaryTransportationResult, PrimaryTransportationAssessment,
    TransportationOption, TransportationMode, ConvenienceLevel,
)
from trip_planner.models.trip import TripRequest, TravellerGroup, TripConstraints
from trip_planner.services.research import ResearchSession
from trip_planner.services.research_validation import sanitize_primary, sanitize_discovery
from trip_planner.services.transportation_validation import validate_transportation


def session():
    return ResearchSession("primary_transportation", "Tbilisi, Georgia", ResearchBudget(search_calls=1))


def evidence(s):
    data = s.record("search", {
        "status": "ok", "provider": "tavily", "retrieved_at": "2026-12-26T00:00:00Z",
        "results": [{"url": "https://example.com/route", "title": "Route",
                     "content": "Nonstop aircraft route, 3.5 hours each way."}],
    })
    return data["results"][0]["evidence_id"]


def candidate():
    return DestinationCandidate(city_or_region="Tbilisi", country="Georgia", suitability_rationale="Nature")


def request():
    return TripRequest(origin="Dubai", duration_days=5, travellers=TravellerGroup(adults=2),
        constraints=TripConstraints(max_flight_hours=4, direct_flights_only=True))


def primary(ids, duration=3.5, nonstop=True):
    return PrimaryTransportationResult(assessments=[PrimaryTransportationAssessment(
        city_or_region="Tbilisi", country="Georgia", options=[TransportationOption(
            mode=TransportationMode.FLIGHT, departure_hub="Dubai", arrival_hub="Tbilisi",
            description="Flight", convenience=ConvenienceLevel.HIGH, nonstop=nonstop,
            estimated_max_flight_segment_hours=duration, evidence_ids=ids,
            flight_duration_evidence_ids=ids, nonstop_evidence_ids=ids,
        )],
    )])


class ResearchServiceTests(unittest.TestCase):
    def test_budget_counts_attempts(self):
        s = session()
        self.assertTrue(s.reserve("search"))
        self.assertFalse(s.reserve("search"))
        self.assertEqual(s.metrics()["tool_calls"]["search"], 1)
        self.assertEqual(s.metrics()["tool_denied"]["search"], 1)

    def test_session_isolation_and_no_content(self):
        s = session()
        ref = evidence(s)
        self.assertEqual(s.valid_ids([ref, ref, "invented"]), [ref])
        self.assertEqual(session().valid_ids([ref]), [])
        self.assertNotIn("content", s.evidence[ref].model_dump())
        self.assertIn("https://example.com/route", s.discovered_urls)

    def test_failed_tools_not_evidence(self):
        s = session()
        s.record("search", {"status": "error"})
        s.record("maps", {"status": "partial_match"})
        self.assertFalse(s.evidence)
        self.assertEqual(s.metrics()["tool_failures"], {"search": 1, "maps": 1})

    def test_map_only_has_metadata(self):
        s = session()
        data = s.record("maps", {"status": "ok", "provider": "google_maps",
            "attribution": "Google Maps", "retrieved_at": "2026-12-26T00:00:00Z",
            "distance_meters": 1000, "duration_seconds": 100})
        item = s.evidence[data["evidence_id"]].model_dump()
        self.assertNotIn("distance_meters", item)
        self.assertEqual(item["attribution"], "Google Maps")

    def test_extraction_must_be_discovered(self):
        s = session()
        data = s.record("extract", {"status": "ok", "provider": "tavily",
            "retrieved_at": "2026-12-26T00:00:00Z",
            "results": [{"url": "https://example.com/unknown", "content": "text"}]})
        self.assertNotIn("evidence_id", data["results"][0])

    def test_fake_ids_removed_and_no_shortlist(self):
        s = session()
        result = sanitize_primary(primary(["invented"]), s, 2)
        self.assertIsNone(result.assessments[0].options[0].nonstop)
        v = validate_transportation(request(), [candidate()], result, require_evidence=True)
        self.assertFalse(v.shortlisted_destinations)
        self.assertEqual(v.evaluated_destinations[0].evidence_status, "insufficient_evidence")

    def test_valid_citation_supports_provisional_shortlist(self):
        s = session()
        result = sanitize_primary(primary([evidence(s)]), s, 2)
        v = validate_transportation(request(), [candidate()], result, require_evidence=True)
        self.assertEqual(len(v.shortlisted_destinations), 1)
        self.assertEqual(v.evaluated_destinations[0].evidence_status, "provisionally_eligible")

    def test_supported_conflict_not_shortlisted(self):
        s = session()
        result = sanitize_primary(primary([evidence(s)], duration=5), s, 2)
        v = validate_transportation(request(), [candidate()], result, require_evidence=True)
        self.assertFalse(v.shortlisted_destinations)
        self.assertEqual(v.evaluated_destinations[0].evidence_status, "estimated_conflict")

    def test_discovery_fake_evidence(self):
        s = session()
        c = candidate()
        c.evidence_ids = ["fake", evidence(s)]
        result = sanitize_discovery(DestinationDiscoveryResult(candidates=[c]), s)
        self.assertEqual(len(result.candidates[0].evidence_ids), 1)