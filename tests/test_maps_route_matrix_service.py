"""Synthetic provider fixtures; no live Google Maps call."""
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from pydantic import ValidationError
from trip_planner.services.maps_route_matrix import (
    ENDPOINT, FIELD_MASK, MapsRouteMatrixError, MapsRouteMatrixInput, compute_route_matrix,
)


def element(i, j, seconds, meters, **extra):
    return dict(originIndex=i, destinationIndex=j, status={},
                condition="ROUTE_EXISTS", duration=f"{seconds}s",
                distanceMeters=meters, **extra)


class MapsRouteMatrixTests(unittest.TestCase):
    def setUp(self):
        config = patch("trip_planner.services.maps_route_matrix.get_settings")
        http = patch("trip_planner.services.maps_route_matrix.build_opener")
        self.config, self.http = config.start(), http.start()
        self.addCleanup(config.stop)
        self.addCleanup(http.stop)
        self.config.return_value.get_api_key.return_value = "fake-secret"

    def response(self, data):
        self.http.return_value.open.return_value = io.BytesIO(json.dumps(data).encode())

    def test_square_out_of_order_and_asymmetric(self):
        self.response([element(1, 0, 240, 900), element(0, 1, "180.25", 850),
                       element(1, 1, 0, 0), element(0, 0, 0, 0)])
        r = compute_route_matrix(["A", "B"])
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.duration_seconds, [[0, 181], [240, 0]])
        self.assertEqual(r.distance_meters, [[0, 850], [900, 0]])
        self.assertEqual(r.requested_elements, 4)
        self.http.return_value.open.assert_called_once()
        request = self.http.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, ENDPOINT)
        self.assertEqual(request.get_header("X-goog-fieldmask"), FIELD_MASK)
        self.assertEqual(request.get_header("X-goog-api-key"), "fake-secret")
        self.assertNotIn("fake-secret", r.model_dump_json())
        payload = json.loads(request.data)
        self.assertEqual(payload["routingPreference"], "TRAFFIC_UNAWARE")
        self.assertEqual(payload["origins"], [{"waypoint": {"address": "A"}}, {"waypoint": {"address": "B"}}])
        self.assertEqual(payload["destinations"], payload["origins"])

    def test_rectangular_and_non_driving_options(self):
        for mode in ("WALK", "BICYCLE", "TRANSIT"):
            self.response([element(0, 1, 300, 500), element(0, 0, 120, 100)])
            r = compute_route_matrix(["A"], ["B", "C"], mode)
            self.assertEqual(r.duration_seconds, [[120, 300]])
            self.assertEqual(r.requested_elements, 2)
            self.assertIsNone(r.routing_preference)
            request = self.http.return_value.open.call_args.args[0]
            self.assertNotIn("routingPreference", json.loads(request.data))
            self.assertEqual(json.loads(request.data)["travelMode"], mode)

    def test_protobuf_default_indices_and_zero_distance(self):
        self.response([{"condition": "ROUTE_EXISTS", "status": {}, "duration": "0s"}])
        r = compute_route_matrix(["A"])
        self.assertEqual(r.duration_seconds, [[0]])
        self.assertEqual(r.distance_meters, [[0]])

    def test_partial_missing_no_route_and_provider_error(self):
        self.response([element(0, 0, 0, 0), {"originIndex": 0, "destinationIndex": 1,
                       "status": {}, "condition": "ROUTE_NOT_FOUND"},
                       {"originIndex": 1, "destinationIndex": 0, "status": {"code": 3, "message": "secret"}}])
        r = compute_route_matrix(["A", "B"])
        self.assertEqual(r.status, "partial")
        self.assertEqual(r.cell_status, [["ok", "no_route"], ["provider_error", "missing"]])
        self.assertEqual(r.duration_seconds, [[0, None], [None, None]])
        self.assertEqual(r.usable_elements, 1)
        self.assertNotIn("secret", r.model_dump_json())

    def test_duplicate_pair_quarantined(self):
        self.response([element(0, 0, 30, 20), element(0, 0, 40, 20)])
        r = compute_route_matrix(["A"], ["B"])
        self.assertEqual(r.cell_status, [["invalid"]])
        self.assertEqual(r.duration_seconds, [[None]])

    def test_fallback_and_malformed_values_not_usable(self):
        self.response([element(0, 0, 10, 20, fallbackInfo={"routingMode": "FALLBACK_TRAFFIC_UNAWARE"}),
                       element(0, 1, "invalid", 800), element(0, 2, 0, 0)])
        r = compute_route_matrix(["A"], ["B", "C", "D"])
        self.assertEqual(r.status, "no_usable_routes")
        self.assertEqual(r.cell_status, [["fallback", "invalid", "invalid"]])

    def test_invalid_response_and_out_of_bounds(self):
        for data in [{"error": "fake-secret"}, [element(2, 0, 35, 4)], [element(True, 0, 2, 5)], [None]]:
            self.response(data)
            with self.assertRaises(MapsRouteMatrixError) as error:
                compute_route_matrix(["A"], ["B"])
            self.assertNotIn("fake-secret", str(error.exception))

    def test_validation_before_request(self):
        for args in [([], None), (["A"] * 5, None), (["A", " a "], None),
                     ([str(i) for i in range(6)], None), ([" "], None), (["A"], [])]:
            with self.subTest(args=args), self.assertRaises(ValidationError):
                compute_route_matrix(*args)
        self.http.assert_not_called()

    def test_missing_key_and_sanitized_failures(self):
        self.config.return_value.get_api_key.side_effect = ValueError("fake-secret")
        with self.assertRaisesRegex(MapsRouteMatrixError, "GOOGLE_MAPS_API_KEY"):
            compute_route_matrix(["A"])
        self.http.assert_not_called()
        self.config.return_value.get_api_key.side_effect = None
        for failure in [HTTPError(ENDPOINT, 429, "fake-secret", {}, None), URLError("fake-secret")]:
            self.http.return_value.open.reset_mock()
            self.http.return_value.open.side_effect = failure
            with self.assertRaises(MapsRouteMatrixError) as error:
                compute_route_matrix(["A"])
            self.assertNotIn("fake-secret", str(error.exception))
            self.http.return_value.open.assert_called_once()

    def test_maximum_matrix_count(self):
        self.response([])
        r = compute_route_matrix(["A", "B", "C", "D", "E"])
        self.assertEqual(r.requested_elements, 25)
        self.assertEqual(r.usable_elements, 0)
        self.assertEqual(r.cell_status, [["missing"] * 5 for _ in range(5)])


if __name__ == "__main__":
    unittest.main()
