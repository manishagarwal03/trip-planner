import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from pydantic import ValidationError

from trip_planner.config.settings import Settings
from trip_planner.services.maps_route import (
    FIELD_MASK, MapsRouteError, MapsRouteInput, compute_route,
)

class TestMapsCredentials(unittest.TestCase):
    def test_environment_loads_key(self):
        with patch.dict(os.environ, {"GOOGLE_MAPS_API_KEY": "fake-maps-key"}):
            settings = Settings(_env_file=None)
            self.assertEqual(settings.get_api_key("google_maps"), "fake-maps-key")
            self.assertNotIn("fake-maps-key", repr(settings))

    def test_tavily_credential_preserved(self):
        settings = Settings(_env_file=None, tavily_api_key="test-key")
        self.assertEqual(settings.get_api_key("tavily"), "test-key")


class TestMapsRouteService(unittest.TestCase):
    def setUp(self):
        self.settings_patch = patch("trip_planner.services.maps_route.get_settings")
        self.open_patch = patch("trip_planner.services.maps_route.urlopen")
        self.settings_mock = self.settings_patch.start()
        self.open_mock = self.open_patch.start()
        self.addCleanup(self.settings_patch.stop)
        self.addCleanup(self.open_patch.stop)
        self.settings_mock.return_value = Settings(_env_file=None, google_maps_api_key="fake-key")

    def response(self, data):
        self.open_mock.return_value = io.BytesIO(json.dumps(data).encode())

    def test_input_validation(self):
        for origin, destination, mode in [
            (" ", "B", "DRIVE"), ("A", "", "DRIVE"), ("A", "B", "FLIGHT"),
        ]:
            with self.subTest(mode=mode), self.assertRaises(ValidationError):
                MapsRouteInput(origin=origin, destination=destination, travel_mode=mode)
        self.open_mock.assert_not_called()

    def test_drive_request_and_response(self):
        self.response({
            "routes": [{"distanceMeters": 155000, "duration": "10800.5s",
                        "warnings": ["Provider warning"]}],
            "geocodingResults": {
                "origin": {"placeId": "test-origin", "type": ["locality"]},
                "destination": {"placeId": "test-destination"},
            },
        })
        result = compute_route("Tbilisi, Georgia", "Stepantsminda, Georgia")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.distance_meters, 155000)
        self.assertEqual(result.duration_seconds, 10801)
        self.assertEqual(result.origin_match.place_id, "test-origin")
        self.assertIn("Provider warning", result.warnings)
        self.assertEqual(result.attribution, "Google Maps")
        request = self.open_mock.call_args.args[0]
        self.assertEqual(request.get_header("X-goog-api-key"), "fake-key")
        self.assertEqual(request.get_header("X-goog-fieldmask"), FIELD_MASK)
        self.assertNotIn("fake-key", request.full_url)
        payload = json.loads(request.data)
        self.assertEqual(payload["routingPreference"], "TRAFFIC_UNAWARE")
        self.assertEqual(payload["origin"]["address"], "Tbilisi, Georgia")
        self.assertFalse(payload["computeAlternativeRoutes"])

    def test_non_driving_no_routing_preference(self):
        for mode in ("WALK", "BICYCLE", "TRANSIT"):
            with self.subTest(mode=mode):
                self.response({"routes": [{"distanceMeters": 50, "duration": "60s"}]})
                result = compute_route("A, Georgia", "B, Georgia", mode)
                body = json.loads(self.open_mock.call_args.args[0].data)
                self.assertNotIn("routingPreference", body)
                self.assertEqual(body["travelMode"], mode)
                self.assertTrue(result.warnings)

    def test_partial_geocoding(self):
        self.response({
            "routes": [{"distanceMeters": 1000, "duration": "60s"}],
            "geocodingResults": {"origin": {"partialMatch": True}},
        })
        result = compute_route("A", "B")
        self.assertEqual(result.status, "partial_match")
        self.assertTrue(result.origin_match.partial_match)

    def test_no_route(self):
        self.response({})
        result = compute_route("A", "B", "TRANSIT")
        self.assertEqual(result.status, "no_route")
        self.assertIsNone(result.distance_meters)
        self.assertIsNone(result.duration_seconds)

    def test_bad_geocoding(self):
        self.response({"geocodingResults": {"origin": {"geocoderStatus": {"code": 5}}}})
        with self.assertRaisesRegex(MapsRouteError, "resolve"):
            compute_route("A", "B")

    def test_invalid_provider_response(self):
        for payload in [
            {"routes": [{"distanceMeters": 10, "duration": "unknown"}]},
            {"routes": [{"duration": "60s"}]},
            {"error": {"code": 400}},
            [],
        ]:
            with self.subTest(payload=payload):
                self.response(payload)
                with self.assertRaisesRegex(MapsRouteError, "invalid route data"):
                    compute_route("A", "B")

    def test_missing_key(self):
        self.settings_mock.return_value = Settings(_env_file=None, google_maps_api_key=None)
        with self.assertRaisesRegex(MapsRouteError, "GOOGLE_MAPS_API_KEY"):
            compute_route("A", "B")
        self.open_mock.assert_not_called()

    def test_http_error(self):
        self.open_mock.side_effect = HTTPError(
            "https://routes.googleapis.com/directions/v2:computeRoutes",
            403, "Forbidden", {}, None,
        )
        with self.assertRaisesRegex(MapsRouteError, "HTTP 403"):
            compute_route("A", "B")

    def test_connection_error(self):
        self.open_mock.side_effect = URLError("offline")
        with self.assertRaisesRegex(MapsRouteError, "connection"):
            compute_route("A", "B")
