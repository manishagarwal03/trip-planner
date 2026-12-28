"""Mocked HTTP only; no API key or external request."""
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from pydantic import ValidationError
from trip_planner.services.maps_places import (
    ENDPOINT, MapsPlacesError, MapsPlacesInput, search_places,
)

def fixture():
    return {"summary": "Synthetic test property [0].",
            "places": [{"id": "fixture-place", "place": "places/fixture-place",
                        "googleMapsLinks": {"placeUrl": "https://www.google.com/maps?cid=123",
                                            "reviewsUrl": "https://www.google.com/maps?cid=123&reviews=1"},
                        "attribution": {"title": "Google Maps", "url": "https://maps.google.com/"}}],
            "contentToken": "unused-test-token"}


class MapsPlacesTests(unittest.TestCase):
    def setUp(self):
        settings = patch("trip_planner.services.maps_places.get_settings")
        http = patch("trip_planner.services.maps_places.urlopen")
        self.config = settings.start()
        self.http = http.start()
        self.addCleanup(settings.stop)
        self.addCleanup(http.stop)
        self.config.return_value.get_api_key.return_value = "fake-maps-key"

    def set_response(self, data):
        self.http.return_value = io.BytesIO(json.dumps(data).encode())

    def test_one_essentials_request_and_sources(self):
        self.set_response(fixture())
        result = search_places("family hotels in Tbilisi, Georgia")
        self.http.assert_called_once()
        req = self.http.call_args.args[0]
        self.assertEqual(req.full_url, ENDPOINT)
        self.assertEqual(req.get_header("X-goog-api-key"), "fake-maps-key")
        self.assertNotIn("fake-maps-key", req.full_url)
        self.assertEqual(json.loads(req.data), {"textQuery": "family hotels in Tbilisi, Georgia",
            "languageCode": "en", "pageSize": 3, "includeExtendedDetails": False})
        self.assertEqual(result.summary, fixture()["summary"])
        self.assertEqual(result.sources[0].index, 0)
        self.assertEqual(result.sources[0].place_id, "fixture-place")
        self.assertEqual(result.sources[0].attribution_url, "https://maps.google.com/")
        self.assertNotIn("unused-test-token", result.model_dump_json())

    def test_invalid_queries_and_pro_limit(self):
        for kwargs in [{"query": " "}, {"query": "a"*401}, {"query": "hotels", "max_results": 6},
                       {"query": "hotels", "max_results": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                MapsPlacesInput(**kwargs)
        self.http.assert_not_called()

    def test_missing_key(self):
        self.config.return_value.get_api_key.side_effect = ValueError("secret")
        with self.assertRaisesRegex(MapsPlacesError, "GOOGLE_MAPS_API_KEY"):
            search_places("hotel in Tbilisi")
        self.http.assert_not_called()

    def test_no_results(self):
        self.set_response({})
        self.assertEqual(search_places("hotel in Tbilisi").status, "no_results")

    def test_invalid_link_and_broken_citation_fail_closed(self):
        for payload in [dict(fixture(), summary="Bad [4]"), {"summary": "Bad", "places": [
                {"id": "fixture", "googleMapsLinks": {"placeUrl": "https://example.com/spoof"}}]}]:
            self.set_response(payload)
            with self.assertRaisesRegex(MapsPlacesError, "source data"):
                search_places("hotel in Tbilisi")

    def test_api_errors_sanitized_no_retry(self):
        for error in [HTTPError(ENDPOINT, 403, "secret", {}, None), URLError("secret")]:
            self.http.reset_mock()
            self.http.side_effect = error
            with self.assertRaises(MapsPlacesError) as caught:
                search_places("hotel in Tbilisi")
            self.assertNotIn("secret", str(caught.exception))
            self.http.assert_called_once()

    def test_invalid_json(self):
        self.http.return_value = io.BytesIO(b"not JSON")
        with self.assertRaisesRegex(MapsPlacesError, "invalid JSON"):
            search_places("hotel in Tbilisi")


if __name__ == "__main__":
    unittest.main()