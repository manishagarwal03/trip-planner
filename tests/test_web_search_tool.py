import json
from datetime import datetime, timezone
from unittest.mock import patch

from trip_planner.services.web_search import (
    WebSearchError, WebSearchInput, WebSearchResponse,
)
from trip_planner.tools.web_search import WebSearchTool


def test_tool_schema():
    tool = WebSearchTool()
    assert tool.name == "web_search"
    assert tool.args_schema is WebSearchInput


@patch("trip_planner.tools.web_search.search_web")
def test_tool_result(search_mock):
    search_mock.return_value = WebSearchResponse(
        query="roads", retrieved_at=datetime.now(timezone.utc), results=[]
    )
    result = json.loads(WebSearchTool().run(query="roads", max_results=2))
    assert result["status"] == "ok"
    assert result["results"] == []
    search_mock.assert_called_once_with("roads", 2)


@patch("trip_planner.tools.web_search.search_web")
def test_tool_error(search_mock):
    search_mock.side_effect = WebSearchError("Search provider returned HTTP 429.")
    result = json.loads(WebSearchTool().run(query="roads"))
    assert result["status"] == "error"
    assert "429" in result["error"]
