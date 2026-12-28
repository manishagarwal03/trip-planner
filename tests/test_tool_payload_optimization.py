"""Synthetic provider fixtures only; no network calls."""
from copy import deepcopy
from datetime import date, timedelta
import importlib.util
import json
import unittest
from unittest.mock import patch

from scripts.benchmark_agent_tools import safe_metric
from trip_planner.models.conversation import Capability, ConversationState, TripContext
from trip_planner.models.research import ResearchBudget
from trip_planner.services.direct_lookup import DirectLookupSession
from trip_planner.services.live_research import LiveResearchSession, LiveToolPolicy
from trip_planner.services.lookup_policy import flight_prerequisites_present
from trip_planner.services.research import ResearchSession
from trip_planner.services.research_contract import evaluate, retryable
from trip_planner.services.tool_payload import serialize_tool_payload


class PayloadTests(unittest.TestCase):
    def test_web_projection_preserves_all_sources_and_truncation(self):
        data = {"status": "partial", "provider": "tavily", "retrieved_at": "today",
                "query": "road restrictions", "requested_urls": ["https://example.com/road"],
                "results": [
                    {"url": "https://example.com/road", "content": "Exact evidence — გზები",
                     "evidence_id": "e1", "truncated": True, "original_characters": 9000},
                    {"url": "https://example.com/second", "content": "Other text", "evidence_id": "e2",
                     "context_truncated": True, "original_characters": 5000},
                    {"url": "https://example.com/third", "content": "Third", "evidence_id": "e3",
                     "truncated": False, "original_characters": 5}],
                "failed_results": [{"url": "https://example.com/failure", "error": "failed"}]}
        original = deepcopy(data)
        payload, metric = serialize_tool_payload("extract", data)
        out = json.loads(payload)
        self.assertEqual(data, original)
        self.assertNotIn("query", out)
        self.assertNotIn("requested_urls", out)
        self.assertEqual(out["results"][:2], data["results"][:2])
        self.assertEqual(out["results"][2]["content"], "Third")
        self.assertFalse(out["results"][2]["truncated"])
        self.assertEqual(out["failed_results"], data["failed_results"])
        self.assertEqual(metric["returned_chars"], len(payload))
        self.assertEqual(metric["original_chars"], len(json.dumps(data, ensure_ascii=False)))
        self.assertLess(metric["returned_chars"], metric["original_chars"])

    def test_search_full_evidence_and_legacy_format(self):
        data = {"status": "ok", "provider": "tavily", "retrieved_at": "today",
                "query": "nature", "results": [{"url": "https://example.com", "title": "Example", "content": "text"}]}
        session = ResearchSession("chat_discovery", "fixture", ResearchBudget())
        data = session.record("search", data)
        result = json.loads(session.model_payload("search", data))
        self.assertEqual(result["results"], data["results"])
        self.assertEqual(len(session.evidence), 1)
        legacy = ResearchSession("destination_discovery", "fixture", ResearchBudget())
        self.assertEqual(legacy.model_payload("search", data), json.dumps(data, ensure_ascii=False))
        self.assertEqual(len(legacy.metrics()["tool_payload_events"]), 1)

    def test_places_and_fare_display_fields(self):
        place = {"status": "ok", "summary": "Property [0]", "attribution": "Google Maps",
                 "sources": [{"index": 0, "place_id": "internal", "evidence_id": "e1",
                              "place_url": "https://maps.google.com/maps?cid=1",
                              "reviews_url": "https://maps.google.com/maps?cid=1",
                              "attribution": "Google Maps", "attribution_url": None}],
                 "limitations": ["not confirmed"]}
        fare = {"status": "ok", "request": {"return_date": None, "children": 0, "currency": "AED"},
                "options": [{"itinerary_id": "internal", "reported_price": "5328.8",
                             "price_updated_at": None, "legs": [{"stops": 0, "flight_mode_inferred": False,
                                      "duration_minutes": 215, "departure_local": "2027-02-15T12:20:00"}]}],
                "matching_count": 1, "evidence_id": "e2", "limitations": ["not guaranteed"]}
        for kind, original, key, omitted in (("places", place, "sources", "place_id"),
                                               ("flights", fare, "options", "itinerary_id")):
            expected = deepcopy(original)
            expected[key][0].pop(omitted)
            out = json.loads(serialize_tool_payload(kind, original)[0])
            self.assertEqual(out, expected)
            self.assertIn(omitted, original[key][0])

    def test_error_and_no_route_are_not_rewritten(self):
        for kind, data in [
            ("search", {"status": "error", "error": "unavailable", "query": "fixture"}),
            ("route", {"status": "no_route", "distance_meters": None, "duration_seconds": None, "warnings": ["unknown"]}),
            ("flights", {"status": "no_matching_results", "options": [], "matching_count": 0})]:
            self.assertEqual(json.loads(serialize_tool_payload(kind, data)[0]), data)

    def test_no_content_or_identifiers_in_benchmark_metric(self):
        raw = {"tool_payload_events": [{"tool": "places", "original_chars": 100,
                 "returned_chars": 90, "content": "SECRET"}, {"tool": "SECRET", "original_chars": 5, "returned_chars": 3}],
               "tool_exposures": [["maps_experience_places", "SECRET"]], "flight_schema_omitted": True}
        out = safe_metric(raw)
        self.assertNotIn("SECRET", json.dumps(out))
        self.assertEqual(out["tool_payload_events"], [{"tool": "places", "original_chars": 100, "returned_chars": 90}])
        self.assertEqual(out["tool_exposures"], [["maps_experience_places"]])


class FlightExposureTests(unittest.TestCase):
    def setUp(self):
        self.policy = LiveToolPolicy(maps=True, flights=True,
            no_model_training_confirmed=True, paid_flight_subscription_confirmed=True)
        self.day = date.today() + timedelta(days=40)

    def build(self, context, message, *, narrow=True):
        session = ResearchSession("chat_itinerary", "fixture", ResearchBudget())
        state = ConversationState(context=context)
        session.live = LiveResearchSession(session, DirectLookupSession(maps_limit=5, flight_limit=1),
            self.policy, Capability.ITINERARY, state, message, narrow_exposure=narrow)
        return session

    def test_missing_prerequisites_hide_only_flight_schema_and_do_not_retry(self):
        session = self.build(TripContext(), "Find live flights")
        self.assertEqual(set(session.live.limits), {"places", "route"})
        self.assertTrue(session.live.flight_schema_omitted)
        self.assertEqual(evaluate(session, ("flights",)), {"flights": "unavailable"})
        self.assertEqual(retryable(session, {"flights": "unavailable"}), ())
        self.assertEqual(session.live.shared.calls["flights"], 0)

    def test_valid_context_or_explicit_date_keeps_flights(self):
        party = {"adults": 2, "children_count": 0}
        for ctx, message in [(TripContext(travellers=party, start_date=self.day), "live flights"),
                             (TripContext(travellers=party), f"live flights departing {self.day}")]:
            self.assertIn("flights", self.build(ctx, message).live.limits)
        self.assertNotIn("flights", self.build(TripContext(travellers=party), "live flights").live.limits)

    def test_history_user_only_and_legacy_unchanged(self):
        party = {"adults": 2, "children_count": 1}
        state = ConversationState(context=TripContext(travellers=party),
            history=[{"role": "assistant", "text": f"Try {self.day}"}])
        self.assertFalse(flight_prerequisites_present(state, "find flights"))
        state.history.append(type(state.history[0])(role="user", text=f"Depart {self.day}"))
        self.assertTrue(flight_prerequisites_present(state, "find flights"))
        self.assertIn("flights", self.build(TripContext(), "test", narrow=False).live.limits)

    @unittest.skipUnless(importlib.util.find_spec("crewai"), "CrewAI not installed")
    def test_task_tool_adapters_collect_metrics_without_provider_call(self):
        from trip_planner.tools.live_research import build_live_tools
        from trip_planner.tools.research import research_tools
        session = self.build(TripContext(), "find local places")
        tools = {t.name: t for t in build_live_tools(session.live) + research_tools(session)}
        self.assertNotIn("flight_search", tools)
        with patch.object(type(session.live), "places", return_value={"status": "error", "error": "fixture"}):
            out = json.loads(tools["maps_experience_places"]._run("Tbilisi"))
        self.assertEqual(out["status"], "error")
        self.assertEqual(session.tool_payload_events[-1]["tool"], "places")
        # Rejection occurs before any extract provider request.
        out = json.loads(tools["web_extract"]._run(["https://example.com"]))
        self.assertEqual(out["status"], "error")
        self.assertEqual(session.tool_payload_events[-1]["tool"], "extract")


if __name__ == "__main__":
    unittest.main()