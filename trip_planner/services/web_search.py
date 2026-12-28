"""Provider-backed search, independent of CrewAI."""

import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from trip_planner.config.settings import get_settings


class WebSearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=400,
                       description="Focused public web search query.")
    max_results: int = Field(default=3, ge=1, le=5,
                             description="Maximum number of sources to retrieve.")


class SearchResult(BaseModel):
    title: str
    url: HttpUrl
    content: str


class WebSearchResponse(BaseModel):
    query: str
    provider: str = "tavily"
    retrieved_at: datetime
    results: list[SearchResult]


class WebSearchError(RuntimeError):
    """A search could not be completed."""


def search_web(query: str, max_results: int = 3, *,
               include_domains: tuple[str, ...] = ()) -> WebSearchResponse:
    """Return source snippets, not an AI-generated answer."""
    params = WebSearchInput(query=query, max_results=max_results)
    key = get_settings().tavily_api_key
    if key is None or not key.get_secret_value().strip():
        raise WebSearchError("TAVILY_API_KEY is not configured.")

    payload = {
        **params.model_dump(),
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False,
    }
    if include_domains:
        payload["include_domains"] = list(include_domains)
    request = Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key.get_secret_value().strip()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=20) as response:
            data = json.load(response)
    except HTTPError as exc:
        # Do not expose response bodies or credentials in tool errors.
        raise WebSearchError(f"Search provider returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError):
        raise WebSearchError("Search provider connection failed or timed out.") from None
    except (ValueError, UnicodeError):
        raise WebSearchError("Search provider returned invalid JSON.") from None

    try:
        return WebSearchResponse(
            query=params.query,
            retrieved_at=datetime.now(timezone.utc),
            results=data["results"][:params.max_results],
        )
    except (KeyError, TypeError, ValidationError):
        raise WebSearchError("Search provider returned invalid results.") from None