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


def test_visa_search_restricts_authority_and_extract_url():
    from datetime import datetime, timezone
    from trip_planner.services.web_search import WebSearchResponse
    official = "https://uae.mfa.gov.ge/en/visa-information"
    other = "https://example.com/visa"
    response = WebSearchResponse(query="Georgia entry", retrieved_at=datetime.now(timezone.utc),
        results=[{"url": url, "content": "fixture", "title": "source"} for url in (official, other)])
    session = ResearchSession("chat_visa", "Georgia", ResearchBudget(search_calls=2, extract_calls=1),
                              visa_country="Georgia")
    search, extract = research_tools(session)
    with patch("trip_planner.tools.research.search_web", return_value=response) as provider:
        data = json.loads(search._run("Georgia entry"))
        assert [item["url"] for item in data["results"]] == [official]
        assert provider.call_args.kwargs["include_domains"] == ("mfa.gov.ge", "geoconsul.gov.ge")
    assert other not in session.discovered_urls
    with patch.object(WebExtractTool, "_run") as provider:
        assert json.loads(extract._run([other]))["status"] == "error"
        provider.assert_not_called()


def test_visa_unknown_authority_never_searches():
    session = ResearchSession("chat_visa", "France", ResearchBudget(search_calls=1, extract_calls=0),
                              visa_country="France")
    search, = research_tools(session)
    with patch("trip_planner.tools.research.search_web") as provider:
        assert json.loads(search._run("France entry"))["status"] == "error"
        provider.assert_not_called()