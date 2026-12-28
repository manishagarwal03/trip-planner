import unittest
from datetime import date, timedelta, datetime, timezone
from unittest.mock import patch

from trip_planner.services.direct_lookup import DirectLookupSession, parse_lookup
from trip_planner.services.maps_places import MapsPlacesResponse
from trip_planner.services.maps_route_matrix import MapsRouteMatrixResponse
from trip_planner.services.flight_search import FlightSearchError

NOW = datetime.now(timezone.utc)


class DirectLookupTests(unittest.TestCase):
    def test_plain_conversation_not_intercepted(self):
        for message in ("Hi", "Suggest places to visit", "Compare hotels", "Find flights to Georgia"):
            self.assertIsNone(parse_lookup(message))

    def test_public_debug_lookup(self):
        req = parse_lookup('/route "Tbilisi, Georgia" "Kazbegi, Georgia" --mode DRIVE')
        self.assertEqual(req.kind, "route")
        self.assertEqual(req.params.destination, "Kazbegi, Georgia")
        self.assertEqual(parse_lookup('/places "hotels in Tbilisi"').kind, "places")
        self.assertIsNone(parse_lookup("Google Maps places: hotels in Tbilisi"))

    def test_flight_dates_and_counts_explicit(self):
        day = date.today() + timedelta(days=40)
        with self.assertRaises(ValueError):
            parse_lookup(f"/flights DXB TBS {day}")
        req = parse_lookup(f"/flights DXB TBS {day} --adults 2 --children 1 --nonstop-only --max-journey-minutes 240")
        self.assertTrue(req.params.nonstop_only)
        self.assertEqual(req.params.max_journey_minutes, 240)
        self.assertEqual(req.params.adults, 2)

    def test_flights_default_disabled_and_cap_survives_failure(self):
        day = date.today() + timedelta(days=40)
        req = parse_lookup(f"/flights DXB TBS {day} --adults 2 --children 1")
        with patch("trip_planner.services.direct_lookup.search_flights", side_effect=FlightSearchError("timeout")) as call:
            self.assertEqual(DirectLookupSession().execute(req)[1]["status"], "denied")
            call.assert_not_called()
            session = DirectLookupSession(flight_limit=1)
            self.assertEqual(session.execute(req)[1]["status"], "error")
            self.assertEqual(session.execute(req)[1]["status"], "denied")
            call.assert_called_once()
            self.assertEqual(session.metrics()["estimated_flight_credits"], 2)

    def test_places_unmodified_and_no_content_stored(self):
        fixture = MapsPlacesResponse(status="ok", retrieved_at=NOW, summary="Fixture [0]",
            sources=[{"index":0, "place_id":"fixture", "place_url":"https://maps.google.com/maps?cid=1"}],
            limitations=["Verify amenities."])
        session = DirectLookupSession(maps_limit=1)
        req = parse_lookup('/places "Hotels in Tbilisi, Georgia"')
        with patch("trip_planner.services.direct_lookup.search_places", return_value=fixture) as call:
            reply, metric = session.execute(req)
            self.assertIn("Fixture [0]", reply)
            self.assertIn("https://maps.google.com/maps?cid=1", reply)
            self.assertEqual(metric["token_usage"], {})
            self.assertNotIn("Fixture", str(session.__dict__))
            self.assertEqual(session.execute(req)[1]["status"], "denied")
            call.assert_called_once()

    def test_matrix_elements_and_null(self):
        fixture = MapsRouteMatrixResponse(status="partial", retrieved_at=NOW,
            origins=["A", "B"], destinations=["A", "B"], travel_mode="WALK",
            requested_elements=4, received_elements=4, usable_elements=3,
            duration_seconds=[[0,None],[60,0]], distance_meters=[[0,None],[100,0]],
            cell_status=[["ok","no_route"],["ok","ok"]], warnings=["Fixture"])
        session = DirectLookupSession(matrix_element_limit=4)
        req = parse_lookup("/matrix A B --mode WALK")
        with patch("trip_planner.services.direct_lookup.compute_route_matrix", return_value=fixture) as call:
            reply, metric = session.execute(req)
            self.assertIn("—", reply)
            self.assertEqual(metric["matrix_elements"], 4)
            self.assertEqual(session.execute(req)[1]["status"], "denied")
            call.assert_called_once()


if __name__ == "__main__":
    unittest.main()