import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from trip_planner.models.conversation import TripContext
from trip_planner.models.research import ResearchBudget
from trip_planner.models.visa import EntryRequirement, VisaResearchReport
from trip_planner.services.conversation import validate_report
from trip_planner.services.research import ResearchSession
from trip_planner.services.visa_authority import official_entry_source
from trip_planner.services.visa_research import research_visa_sources
from trip_planner.services.web_search import WebSearchResponse, WebSearchError
from trip_planner.services.web_extract import WebExtractResponse

NOW = datetime.now(timezone.utc)
GE = "https://uae.mfa.gov.ge/en/visa-information"
FR = "https://www.diplomatie.gouv.fr/en/visa/"


class VisaResearchTests(unittest.TestCase):
    def test_authority_is_destination_specific(self):
        self.assertTrue(official_entry_source(GE, "Georgia"))
        self.assertTrue(official_entry_source("https://www.mfa.am/en/visa", "Armenia"))
        self.assertFalse(official_entry_source(FR, "Georgia"))
        for url in ("https://mfa.gov.ge.example.com/a", "https://fakemfa.gov.ge/a",
                    "http://mfa.gov.ge/a", "https://mfa.gov.ge@evil.com/a",
                    "https://mfa.gov.ge:1234/a"):
            self.assertFalse(official_entry_source(url, "Georgia"))
        self.assertFalse(official_entry_source(GE, "France"))

    def test_unknown_country_no_paid_calls(self):
        with patch("trip_planner.services.visa_research.search_web") as search:
            result = research_visa_sources("France", "India")
        search.assert_not_called()
        self.assertEqual(result["status"], "unresolved")

    def test_search_and_extract_only_reviewed_sources(self):
        response = WebSearchResponse(query="fixture", retrieved_at=NOW,
            results=[{"url": u, "title": "Fixture", "content": "text"} for u in (FR, GE)])
        extracted = WebExtractResponse(retrieved_at=NOW, query="", requested_urls=[GE],
            results=[{"url": u, "content": "synthetic fixture", "original_characters": 17,
                      "truncated": False} for u in (GE, FR)], failed_results=[])
        with patch("trip_planner.services.visa_research.search_web", return_value=response) as search, \
             patch("trip_planner.services.visa_research.extract_web", return_value=extracted) as extract:
            result = research_visa_sources("Georgia", "India", "UAE", "Golden Visa")
        self.assertEqual(result["status"], "sources_retrieved")
        self.assertEqual([item["url"] for item in result["sources"]], [GE])
        self.assertEqual(search.call_args.kwargs["include_domains"], ("mfa.gov.ge", "geoconsul.gov.ge"))
        self.assertEqual(extract.call_args.args[0], [GE])
        self.assertIn("Golden Visa", extract.call_args.args[1])
        self.assertEqual((result["search_calls"], result["extract_calls"]), (1,1))

    def test_no_official_result_skips_extraction(self):
        response = WebSearchResponse(query="fixture", retrieved_at=NOW,
            results=[{"url": FR, "title": "Fixture", "content": "text"}])
        with patch("trip_planner.services.visa_research.search_web", return_value=response), \
             patch("trip_planner.services.visa_research.extract_web") as extract:
            result = research_visa_sources("Georgia", "India")
        extract.assert_not_called()
        self.assertEqual(result["status"], "unresolved")

    def test_provider_failure_unresolved(self):
        with patch("trip_planner.services.visa_research.search_web", side_effect=WebSearchError("timeout")):
            result = research_visa_sources("Georgia", "India")
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["extract_calls"], 0)

    def test_report_cannot_cite_wrong_jurisdiction(self):
        session = ResearchSession("chat_visa", "Georgia", ResearchBudget())
        payload = {"status": "ok", "provider": "tavily", "retrieved_at": "fixture",
                   "results": [{"url": FR, "content": "synthetic fixture"}]}
        session.record("search", payload)
        ref = session.record("extract", payload)["results"][0]["evidence_id"]
        report = VisaResearchReport(entry_requirements=[EntryRequirement(
            destination_country="Georgia", passport_nationality="India",
            status="visa_free", evidence_ids=[ref])])
        validate_report(report, session, ctx=TripContext(destination_country="Georgia"))
        self.assertFalse(report.entry_requirements)
        self.assertTrue(any("unresolved" in s for s in report.limitations))


if __name__ == "__main__":
    unittest.main()