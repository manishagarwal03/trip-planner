import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from pydantic import ValidationError

from trip_planner.config.settings import Settings
from trip_planner.services.web_search import (
    WebSearchError,
    WebSearchInput,
    search_web,
)

class TestWebSearchService(unittest.TestCase):
    def test_query_validation(self):
        for query, count in [(" ", 3), ("roads", 0), ("roads", 6)]:
            with self.subTest(query=query, count=count):
                with self.assertRaises(ValidationError):
                    WebSearchInput(query=query, max_results=count)

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_search(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        response = {"results": [
            {"title": "Road source", "url": "https://example.com/roads",
             "content": "Example road information", "score": 0.9}
        ]}
        open_mock.return_value = io.BytesIO(json.dumps(response).encode())
        result = search_web(" roads ", 2)
        self.assertEqual(result.query, "roads")
        self.assertEqual(result.provider, "tavily")
        self.assertEqual(len(result.results), 1)
        self.assertEqual(str(result.results[0].url), "https://example.com/roads")
        request = open_mock.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-key")
        body = json.loads(request.data)
        self.assertEqual(body["max_results"], 2)
        self.assertFalse(body["include_answer"])
        self.assertFalse(body["include_raw_content"])
        self.assertNotIn("include_domains", body)

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_search_with_reviewed_domains(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.return_value = io.BytesIO(b'{"results": []}')
        search_web("visa", include_domains=("mfa.gov.ge", "geoconsul.gov.ge"))
        body = json.loads(open_mock.call_args.args[0].data)
        self.assertEqual(body["include_domains"], ["mfa.gov.ge", "geoconsul.gov.ge"])

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_missing_key(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key=None)
        with self.assertRaisesRegex(WebSearchError, "not configured"):
            search_web("roads")
        open_mock.assert_not_called()

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_http_error(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.side_effect = HTTPError("https://api.tavily.com/search", 429,
                                         "rate limited", {}, None)
        with self.assertRaisesRegex(WebSearchError, "HTTP 429"):
            search_web("roads")

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_empty_results(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.return_value = io.BytesIO(b'{"results": []}')
        self.assertEqual(search_web("roads").results, [])

    @patch("trip_planner.services.web_search.get_settings")
    @patch("trip_planner.services.web_search.urlopen")
    def test_malformed_results(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.return_value = io.BytesIO(b'{"unexpected": []}')
        with self.assertRaisesRegex(WebSearchError, "invalid results"):
            search_web("roads")