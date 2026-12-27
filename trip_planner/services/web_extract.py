"""Extract readable source content through Tavily, independently of CrewAI."""

import json
from datetime import datetime, timezone
from ipaddress import ip_address
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, field_validator

from trip_planner.config.settings import get_settings


MAX_URLS_PER_CALL = 2
MAX_CHARS_PER_PAGE = 8000
CHUNKS_PER_SOURCE = 3


class WebExtractInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    urls: list[str] = Field(
        min_length=1, max_length=MAX_URLS_PER_CALL,
        description="One or two public HTTP(S) URLs selected from search results.",
    )
    query: str = Field(
        default="", max_length=400,
        description="Optional focus for relevant page excerpts. Empty requests page content.",
    )

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, values: list[str]) -> list[str]:
        normalized = []
        for value in values:
            url = HttpUrl(value)
            host = (url.host or "").strip("[]").lower().rstrip(".")
            if url.username or url.password:
                raise ValueError("URLs must not contain credentials.")
            if "." not in host and ":" not in host:
                raise ValueError("URLs must use public host names.")
            if host.endswith((".localhost", ".local", ".internal")):
                raise ValueError("Local URLs are not permitted.")
            try:
                address = ip_address(host)
            except ValueError:
                pass
            else:
                if not address.is_global:
                    raise ValueError("Non-public IP addresses are not permitted.")
            # Ignore page anchors and avoid duplicate extractions in one request.
            normalized.append(str(url).split("#", 1)[0])

        return list(dict.fromkeys(normalized))


class ExtractedPage(BaseModel):
    url: HttpUrl
    content: str
    original_characters: int
    truncated: bool


class FailedPage(BaseModel):
    url: HttpUrl
    error: str


class WebExtractResponse(BaseModel):
    provider: str = "tavily"
    retrieved_at: datetime
    query: str
    requested_urls: list[str]
    results: list[ExtractedPage]
    failed_results: list[FailedPage]


class WebExtractError(RuntimeError):
    """Extraction could not be completed."""


class _ProviderPage(BaseModel):
    url: HttpUrl
    raw_content: str


class _ProviderResponse(BaseModel):
    results: list[_ProviderPage]
    failed_results: list[FailedPage]


def extract_web(urls: list[str], query: str = "") -> WebExtractResponse:
    """Return extracted markdown or relevance-filtered excerpts, with size limits."""
    params = WebExtractInput(urls=urls, query=query)
    # Same environment-backed credential as the search service.
    key = get_settings().tavily_api_key
    if key is None or not key.get_secret_value().strip():
        raise WebExtractError("TAVILY_API_KEY is not configured.")

    payload = {
        "urls": params.urls,
        "extract_depth": "basic",
        "format": "markdown",
        "include_images": False,
    }
    if params.query:
        payload["query"] = params.query
        payload["chunks_per_source"] = CHUNKS_PER_SOURCE

    request = Request(
        "https://api.tavily.com/extract",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key.get_secret_value().strip()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise WebExtractError(f"Extraction provider returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError):
        raise WebExtractError("Extraction provider connection failed or timed out.") from None
    except (ValueError, UnicodeError):
        raise WebExtractError("Extraction provider returned invalid JSON.") from None

    try:
        parsed = _ProviderResponse.model_validate(data)
    except ValidationError:
        raise WebExtractError("Extraction provider returned invalid results.") from None

    results = []
    failed = list(parsed.failed_results)
    for page in parsed.results:
        if not page.raw_content.strip():
            failed.append(FailedPage(url=page.url, error="No readable content returned."))
            continue
        results.append(ExtractedPage(
            url=page.url,
            content=page.raw_content[:MAX_CHARS_PER_PAGE],
            original_characters=len(page.raw_content),
            truncated=len(page.raw_content) > MAX_CHARS_PER_PAGE,
        ))

    return WebExtractResponse(
        retrieved_at=datetime.now(timezone.utc),
        query=params.query,
        requested_urls=params.urls,
        results=results,
        failed_results=failed,
    )