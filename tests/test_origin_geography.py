"""Origin geography must come from explicitly qualified retrieved text."""
from unittest import TestCase
from trip_planner.models.conversation import TripContext
from trip_planner.models.research import ResearchBudget
from trip_planner.services.geographic_resolution import researched_origin_country
from trip_planner.services.research import ResearchSession


class OriginGeographyTests(TestCase):
    def resolve(self, *texts, origin="Bengaluru", country=None):
        session = ResearchSession("chat_discovery", "discovery", ResearchBudget())
        for i, value in enumerate(texts):
            ref = session.record("search", {"status":"ok", "provider":"test", "retrieved_at":"today",
                "results":[{"url":f"https://example.com/{i}", "content":value}]})["results"][0]["evidence_id"]
            session.discovery_geography_text[ref] = value
        session.discovery_geography_text["fake"] = "Bengaluru, Canada"
        return researched_origin_country(TripContext(origin=origin, origin_country=country, travel_scope="domestic"), session)

    def test_explicit_alias_and_region(self):
        for text in ["Bangalore, Karnataka", "Bengaluru (Bangalore), Karnataka, India",
                     "Bengaluru is the capital of Karnataka.", "Bengaluru, India"]:
            country, refs = self.resolve(text)
            self.assertEqual(country, "India", text)
            self.assertTrue(refs, text)

    def test_no_country_inference_from_bare_city_or_destination(self):
        for text in ["Bengaluru", "Bengaluru to Chikmagalur, India", "Kabini, Karnataka, India"]:
            self.assertEqual(self.resolve(text), (None, []), text)

    def test_conflict_and_explicit_user_country(self):
        self.assertEqual(self.resolve("Bengaluru, Karnataka", "Bengaluru, Canada"), (None, []))
        self.assertEqual(self.resolve("Bengaluru, India", country="India"), (None, []))
        self.assertEqual(self.resolve("Springfield, Karnataka", origin="Springfield"), (None, []))