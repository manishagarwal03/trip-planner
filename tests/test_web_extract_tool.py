import json
from datetime import datetime, timezone
from unittest.mock import patch

from trip_planner.services.web_extract import (
    ExtractedPage, FailedPage, WebExtractError, WebExtractInput, WebExtractResponse,
)
from trip_planner.tools.web_extract import WebExtractTool


def test_tool_schema():
    tool = WebExtractTool()
    assert tool.name == "web_extract"
    assert tool.args_schema is WebExtractInput


@patch("trip_planner.tools.web_extract.extract_web")
def test_tool_success(extract_mock):
    extract_mock.return_value = WebExtractResponse(
        retrieved_at=datetime.now(timezone.utc),
        query="roads", requested_urls=["https://example.com/a"],
        results=[ExtractedPage(url="https://example.com/a", content="Roads",
                               original_characters=5, truncated=False)],
        failed_results=[],
    )
    result = json.loads(WebExtractTool().run(urls=["https://example.com/a"], query="roads"))
    assert result["status"] == "ok"
    assert result["results"][0]["content"] == "Roads"
    extract_mock.assert_called_once_with(["https://example.com/a"], "roads")


@patch("trip_planner.tools.web_extract.extract_web")
def test_tool_partial(extract_mock):
    extract_mock.return_value = WebExtractResponse(
        retrieved_at=datetime.now(timezone.utc), query="",
        requested_urls=["https://example.com/a", "https://example.com/b"],
        results=[ExtractedPage(url="https://example.com/a", content="Roads",
                               original_characters=5, truncated=False)],
        failed_results=[FailedPage(url="https://example.com/b", error="Unavailable")],
    )
    result = json.loads(WebExtractTool().run(urls=["https://example.com/a", "https://example.com/b"]))
    assert result["status"] == "partial"
    assert len(result["failed_results"]) == 1


@patch("trip_planner.tools.web_extract.extract_web")
def test_tool_all_failed(extract_mock):
    extract_mock.return_value = WebExtractResponse(
        retrieved_at=datetime.now(timezone.utc), query="",
        requested_urls=["https://example.com/a"], results=[],
        failed_results=[FailedPage(url="https://example.com/a", error="Unavailable")],
    )
    result = json.loads(WebExtractTool().run(urls=["https://example.com/a"]))
    assert result["status"] == "error"
    assert result["results"] == []


@patch("trip_planner.tools.web_extract.extract_web")
def test_tool_error(extract_mock):
    extract_mock.side_effect = WebExtractError("Extraction provider returned HTTP 429.")
    result = json.loads(WebExtractTool().run(urls=["https://example.com/a"]))
    assert result["status"] == "error"
    assert "429" in result["error"]
