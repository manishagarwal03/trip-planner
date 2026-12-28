"""Verify paid/provider policies, validation, budgets and evidence without CrewAI."""
from datetime import date, datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch
from trip_planner.models.conversation import Capability, ConversationState, TripContext
from trip_planner.models.research import ResearchBudget
from trip_planner.services.direct_lookup import DirectLookupSession, parse_lookup
from trip_planner.services.live_research import LiveResearchSession, LiveToolPolicy
from trip_planner.services.flight_search import FlightSearchResponse, FlightSearchError
from trip_planner.services.maps_places import MapsPlacesResponse, MapsPlaceSource
from trip_planner.services.maps_experience_route import MapsExperienceRouteResponse
from trip_planner.services.research import ResearchSession


class LiveResearchTests(unittest.TestCase):
    def setUp(self):
        self.start = date.today()+timedelta(days=40)
        self.end = self.start+timedelta(days=4)
        self.message = f"Find round-trip DXB to TBS departing {self.start} returning {self.end} for 2 adults and 1 child."
        self.state = ConversationState(context=TripContext(
            destination_country="Georgia", start_date=self.start,
            travellers={"adults": 2, "children_count": 1},
            constraints={"direct_flights_only": True, "max_flight_hours": 4}))
        self.policy = LiveToolPolicy(maps=True, flights=True,
            no_model_training_confirmed=True, paid_flight_subscription_confirmed=True)
        self.shared = DirectLookupSession(flight_limit=1, maps_limit=2)

    def live(self, action=Capability.ITINERARY, policy=None):
        session = ResearchSession("chat_"+action.value, "test", ResearchBudget())
        live = LiveResearchSession(session, self.shared, policy or self.policy,
                                   action, self.state, self.message)
        session.live = live
        return live

    def args(self):
        return dict(origin="DXB", destination="TBS", departure_date=str(self.start),
                    return_date=str(self.end), trip_type="round_trip", adults=2,
                    children=1, max_results=10, max_journey_minutes=300)

    def test_policy_confirmation(self):
        for kwargs in ({"maps": True}, {"flights": True, "no_model_training_confirmed": True}):
            with self.assertRaises(ValueError):
                LiveToolPolicy(**kwargs)
        self.assertEqual(self.live(Capability.VISA).limits, {})
        self.assertFalse(self.live(policy=LiveToolPolicy()).limits)
        self.assertNotIn("matrix", self.live().limits)

    def test_shared_direct_specialist_budget_and_exact_fares(self):
        l = self.live()
        def snapshot(params):
            self.assertEqual(params.max_results, 3)
            self.assertEqual(params.max_journey_minutes, 240)
            self.assertTrue(params.nonstop_only)
            return FlightSearchResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
                request=params, received_count=1, matching_count=1, filtered_count=0, invalid_count=0,
                options=[{"itinerary_id": "one", "reported_price": "5328.8", "legs": []}],
                limitations=["Fixture only"])
        with patch("trip_planner.services.live_research.search_flights", side_effect=snapshot) as provider:
            out = l.flights(self.args())
            self.assertEqual(out["status"], "ok")
            self.assertEqual(l.research.evidence[out["evidence_id"]].kind, "flights")
            self.assertIn("5328.8", l.display("Comparison"))
            self.assertTrue(l.used)
            self.assertEqual(self.live().flights(self.args())["status"], "error")
            # Direct debug request shares the same exhausted budget; no call.
            _, metric = self.shared.execute(parse_lookup(
                f"/flights DXB TBS {self.start} --adults 2 --children 1"))
            self.assertEqual(metric["provider_attempts"], 0)
            provider.assert_called_once()

    def test_no_guess_missing_or_invalid_inputs(self):
        with patch("trip_planner.services.live_research.search_flights") as provider:
            live = self.live()
            for changes in ({"destination": "EVN"}, {"children": 0},
                            {"return_date": None}, {"return_date": None, "trip_type": "one_way"}):
                self.assertEqual(live.flights(self.args() | changes)["status"], "error")
            provider.assert_not_called()
            self.assertEqual(self.shared.calls["flights"], 0)

    def test_failure_consumes_attempt_no_retry(self):
        with patch("trip_planner.services.live_research.search_flights", side_effect=FlightSearchError("fixture")) as provider:
            self.assertEqual(self.live().flights(self.args())["status"], "error")
            self.assertEqual(self.live().flights(self.args())["status"], "error")
            provider.assert_called_once()

    def test_places_and_routes_share_budget_and_sources(self):
        l = self.live()
        place = MapsPlacesResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
            summary="Synthetic summary [0]", sources=[MapsPlaceSource(index=0, place_id="fixture",
            place_url="https://maps.google.com/maps?cid=1")])
        route = MapsExperienceRouteResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
            origin="Tbilisi", destination="Kazbegi", travel_mode="DRIVE",
            distance_meters=152000, duration_seconds=10766,
            request_link="https://www.google.com/maps/dir/?api=1", warnings=["fixture warning"])
        with patch("trip_planner.services.live_research.search_places", return_value=place), patch(
            "trip_planner.services.live_research.compute_experience_route", return_value=route):
            data = l.places("hotels in Tbilisi")
            self.assertEqual(data["summary"], place.summary)
            self.assertIn(data["sources"][0]["evidence_id"], l.research.evidence)
            ref = l.route("Tbilisi", "Kazbegi")["evidence_id"]
            self.assertEqual(l.research.map_routes[ref]["distance_meters"], 152000)
            display = l.display("Grounded text")
            self.assertIn("https://maps.google.com/maps?cid=1", display)
            self.assertIn("fixture warning", display)
            self.assertEqual(l.route("A", "B")["status"], "error")
            self.assertEqual(self.shared.calls["route"]+self.shared.calls["places"], 2)

    def test_task_ceiling_and_privacy(self):
        l = self.live(Capability.HOTEL)
        with patch("trip_planner.services.live_research.search_places") as provider:
            self.assertEqual(l.places("email user@example.com")["status"], "error")
            provider.assert_not_called()
            self.assertTrue(l._reserve("places"))
            self.assertFalse(l._reserve("places"))
            self.assertEqual(self.shared.calls["places"], 1)


if __name__ == "__main__":
    unittest.main()