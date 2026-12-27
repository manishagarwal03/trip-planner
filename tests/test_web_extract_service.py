import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from pydantic import ValidationError

from trip_planner.config.settings import Settings
from trip_planner.services.web_extract import (
    MAX_CHARS_PER_PAGE,
    WebExtractError,
    WebExtractInput,
    extract_web,
)

class TestWebExtractService(unittest.TestCase):
    def test_input_validation(self):
        for urls in [
            [], ["https://example.com"] * 3, ["file:///etc/passwd"],
            ["http://localhost"], ["http://127.0.0.1"],
            ["http://[::1]"], ["http://192.168.1.3"],
            ["https://user:pass@example.com"],
        ]:
            with self.subTest(urls=urls), self.assertRaises(ValidationError):
                WebExtractInput(urls=urls)

    def test_deduplication(self):
        params = WebExtractInput(urls=["https://example.com/a#one", "https://example.com/a#two"])
        self.assertEqual(params.urls, ["https://example.com/a"])

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_extract_with_focus(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        response = {"results": [{"url": "https://example.com/roads",
                                 "raw_content": "Example road information"}],
                    "failed_results": []}
        open_mock.return_value = io.BytesIO(json.dumps(response).encode())
        result = extract_web(["https://example.com/roads"], "road restrictions")
        self.assertEqual(result.results[0].content, "Example road information")
        self.assertFalse(result.results[0].truncated)
        request = open_mock.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-key")
        self.assertTrue(request.full_url.endswith("/extract"))
        body = json.loads(request.data)
        self.assertEqual(body["query"], "road restrictions")
        self.assertEqual(body["chunks_per_source"], 3)
        self.assertEqual(body["format"], "markdown")

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_partial_and_truncation(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        response = {"results": [{"url": "https://example.com/a",
                                 "raw_content": "x" * (MAX_CHARS_PER_PAGE + 1)}],
                    "failed_results": [{"url": "https://example.com/b", "error": "Unavailable"}]}
        open_mock.return_value = io.BytesIO(json.dumps(response).encode())
        result = extract_web(["https://example.com/a", "https://example.com/b"])
        self.assertEqual(len(result.results[0].content), MAX_CHARS_PER_PAGE)
        self.assertTrue(result.results[0].truncated)
        self.assertEqual(result.results[0].original_characters, MAX_CHARS_PER_PAGE + 1)
        self.assertEqual(len(result.failed_results), 1)
        body = json.loads(open_mock.call_args.args[0].data)
        self.assertNotIn("query", body)
        self.assertNotIn("chunks_per_source", body)

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_all_failed(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        response = {"results": [], "failed_results": [
            {"url": "https://example.com/a", "error": "Unavailable"}]}
        open_mock.return_value = io.BytesIO(json.dumps(response).encode())
        result = extract_web(["https://example.com/a"])
        self.assertEqual(result.results, [])
        self.assertEqual(len(result.failed_results), 1)

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_empty_content(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        response = {"results": [{"url": "https://example.com/a", "raw_content": " "}],
                    "failed_results": []}
        open_mock.return_value = io.BytesIO(json.dumps(response).encode())
        result = extract_web(["https://example.com/a"])
        self.assertEqual(result.results, [])
        self.assertEqual(len(result.failed_results), 1)

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_missing_key(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key=None)
        with self.assertRaisesRegex(WebExtractError, "not configured"):
            extract_web(["https://example.com"])
        open_mock.assert_not_called()

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_http_error(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.side_effect = HTTPError("https://api.tavily.com/extract", 429,
                                         "rate limited", {}, None)
        with self.assertRaisesRegex(WebExtractError, "HTTP 429"):
            extract_web(["https://example.com"])

    @patch("trip_planner.services.web_extract.get_settings")
    @patch("trip_planner.services.web_extract.urlopen")
    def test_invalid_response(self, open_mock, settings_mock):
        settings_mock.return_value = Settings(tavily_api_key="fake-key")
        open_mock.return_value = io.BytesIO(b'{"unexpected": []}')
        with self.assertRaisesRegex(WebExtractError, "invalid results"):
            extract_web(["https://example.com"])
