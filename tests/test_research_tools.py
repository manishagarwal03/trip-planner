import json
from copy import deepcopy
from unittest.mock import patch

from trip_planner.models.research import ResearchBudget
from trip_planner.services.research import ResearchSession
from trip_planner.tools.research import research_tools
from trip_planner.tools.web_search import WebSearchTool
from trip_planner.tools.web_extract import WebExtractTool


def test_research_tools_share_budget_and_validate_urls():
    session = ResearchSession("primary_transportation", "city", ResearchBudget(
        search_calls=1, extract_calls=2, maps_calls=0, search_results=2))
    search, extract = research_tools(session)
    url = "https://example.com/route"
    data = {"status": "ok", "provider": "tavily", "retrieved_at": "today",
            "results": [{"url": url, "content": "route", "title": "source"}]}
    with patch.object(WebSearchTool, "_run", return_value=json.dumps(data)) as delegate:
        result = json.loads(search._run("route", 5))
        assert result["results"][0]["evidence_id"] in session.evidence
        delegate.assert_called_once_with("route", 2)
        assert json.loads(deepcopy(search)._run("another query"))["status"] == "error"
        assert delegate.call_count == 1
    with patch.object(WebExtractTool, "_run", return_value=json.dumps(data)) as delegate:
        assert json.loads(extract._run(["https://example.com/unknown"]))["status"] == "error"
        delegate.assert_not_called()
        result = json.loads(extract._run([url]))
        assert result["results"][0]["evidence_id"] in session.evidence
        assert delegate.call_count == 1
        assert json.loads(extract._run([url]))["status"] == "error"


def test_research_tool_shortens_content_without_losing_provenance():
    session = ResearchSession("chat_discovery", "Dubai", ResearchBudget(
        search_calls=1, extract_calls=0, maps_calls=0, search_content_chars=300))
    search, = research_tools(session)
    data = {"status": "ok", "provider": "tavily", "retrieved_at": "today",
            "results": [{"url": "https://example.com/route", "content": "a" * 1000,
                         "title": "source"}]}
    with patch.object(WebSearchTool, "_run", return_value=json.dumps(data)):
        item = json.loads(search._run("route"))["results"][0]
        assert len(item["content"]) == 300
        assert item["context_truncated"] is True
        assert item["evidence_id"] in session.evidence
        assert item["url"] in session.discovered_urls
    assert search.model_copy(deep=True) is search