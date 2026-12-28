"""No paid API calls; validate the official REST request/response shape."""
import io
import json
import unittest
from unittest.mock import patch

from trip_planner.services.maps_experience_route import (
    compute_experience_route, MapsExperienceRouteError, ENDPOINT,
)


class MapsExperienceRouteTests(unittest.TestCase):
    def setUp(self):
        self.config = patch("trip_planner.services.maps_experience_route.get_settings").start()
        self.http = patch("trip_planner.services.maps_experience_route.urlopen").start()
        self.addCleanup(patch.stopall)
        self.config.return_value.get_api_key.return_value = "fixture-key"

    def response(self, value):
        self.http.return_value = io.BytesIO(json.dumps(value).encode())

    def test_valid_route_and_attribution(self):
        self.response({"routes": [{"distanceMeters": 152000, "duration": "10766.5s",
            "attribution": {"title": "Google Maps", "url": "https://maps.google.com/"},
            "retrievalToken": "not-retained"}]})
        result = compute_experience_route("Tbilisi, Georgia", "Kazbegi, Georgia")
        self.assertEqual(result.duration_seconds, 10767)
        self.assertEqual(result.distance_meters, 152000)
        self.assertEqual(result.attribution_url, "https://maps.google.com/")
        self.assertNotIn("not-retained", result.model_dump_json())
        self.assertEqual(self.http.call_args.args[0].full_url, ENDPOINT)
        self.assertEqual(json.loads(self.http.call_args.args[0].data), {
            "origin": {"address": "Tbilisi, Georgia"}, "destination": {"address": "Kazbegi, Georgia"},
            "travelMode": "DRIVE", "computeAlternativeRoutes": False, "includePolyline": False})
        self.assertEqual(self.http.call_count, 1)

    def test_walking_warning(self):
        self.response({"routes": [{"distanceMeters": 886, "duration": "682s",
                                   "attribution": {"title": "Google Maps"}}]})
        result = compute_experience_route("A", "B", "WALK")
        self.assertTrue(any("beta" in warning for warning in result.warnings))
        self.assertTrue(result.request_link.startswith("https://www.google.com/maps/dir/"))

    def test_no_route(self):
        self.response({})
        self.assertEqual(compute_experience_route("A", "B").status, "no_route")

    def test_malformed_response_fails_closed(self):
        for route in ({"distanceMeters": -1, "duration": "1s", "attribution": {"title": "Google Maps"}},
                      {"distanceMeters": 1, "duration": "bad", "attribution": {"title": "Google Maps"}},
                      {"distanceMeters": 1, "duration": "1s"},
                      {"distanceMeters": 1, "duration": "1s", "attribution": {"title": "Google Maps", "url": "https://example.org/"}}):
            with self.subTest(route=route):
                self.response({"routes": [route]})
                with self.assertRaises(MapsExperienceRouteError):
                    compute_experience_route("A", "B")


if __name__ == "__main__":
    unittest.main()