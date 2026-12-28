"""Google Maps Experience agent tools: one bounded, live place search.

This module does not cache, persist or send provider content to an LLM. The
caller must display the summary together with its original Google Maps sources.
"""
from datetime import datetime, timezone
import json
from typing import Literal
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, field_validator

from trip_planner.config.settings import get_settings

ENDPOINT = "https://mapstools.googleapis.com/v1:searchText"


class MapsPlacesInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=3, max_length=400,
                       description="Public place search with city and country; no personal information.")
    max_results: int = Field(default=3, ge=1, le=5,
                             description="Maximum results (1–5); Essentials only.")


class MapsPlaceSource(BaseModel):
    """Preserve zero-based position so citations still refer to the right place."""
    index: int
    place_id: str
    place_url: str
    reviews_url: str | None = None
    attribution: str = "Google Maps"
    attribution_url: str | None = None

    @field_validator("place_url", "reviews_url", "attribution_url")
    @classmethod
    def google_link(cls, value):
        if value is None:
            return value
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        # Do not follow URLs. Only display HTTPS Google Maps URLs provided by Google.
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or not (host in {"maps.google.com", "maps.app.goo.gl"}
                        or (host in {"www.google.com", "google.com"}
                            and (parsed.path.startswith("/maps") or parsed.path in {"", "/"})))):
            raise ValueError("Invalid Google Maps source link")
        return value


class MapsPlacesResponse(BaseModel):
    status: Literal["ok", "no_results"]
    provider: Literal["google_maps_experience"] = "google_maps_experience"
    attribution: str = "Google Maps"
    retrieved_at: datetime
    summary: str
    sources: list[MapsPlaceSource] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MapsPlacesError(RuntimeError):
    """Provider failure with a sanitized message."""
    def __init__(self, message, code="provider_error", http_status=None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status



def search_places(query: str, max_results: int = 3) -> MapsPlacesResponse:
    """Search public places. Fixed endpoint and Essentials request options."""
    params = MapsPlacesInput(query=query, max_results=max_results)
    try:
        key = get_settings().get_api_key("google_maps")
    except ValueError:
        raise MapsPlacesError("GOOGLE_MAPS_API_KEY is not configured.", "missing_credentials") from None
    request = Request(
        ENDPOINT,
        data=json.dumps({
            "textQuery": params.query,
            "languageCode": "en",
            "pageSize": params.max_results,
            "includeExtendedDetails": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=25) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise MapsPlacesError(f"Maps Experience agent tools returned HTTP {exc.code}.", "http_error", exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise MapsPlacesError("Maps Experience agent tools connection failed or timed out.", "connection_or_timeout") from None
    except (ValueError, UnicodeError):
        raise MapsPlacesError("Maps Experience agent tools returned invalid JSON.", "invalid_json") from None

    try:
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("Invalid response")
        # Empty protobuf repeated fields may be omitted.
        places = data.get("places", [])
        summary = data.get("summary", "")
        if not isinstance(summary, str) or not isinstance(places, list):
            raise ValueError("Invalid response fields")
        if len(places) > params.max_results:
            raise ValueError("Provider exceeded requested count")
        sources = []
        for index, place in enumerate(places):
            if not isinstance(place, dict) or not isinstance(place.get("id"), str) or not place["id"].strip():
                raise ValueError("Missing place ID")
            links = place["googleMapsLinks"]
            attribution = place.get("attribution") or {}
            if not isinstance(attribution, dict):
                raise ValueError("Invalid attribution")
            sources.append(MapsPlaceSource(
                index=index, place_id=place["id"], place_url=links["placeUrl"],
                reviews_url=links.get("reviewsUrl"),
                attribution=attribution.get("title") or "Google Maps",
                attribution_url=attribution.get("url"),
            ))
        refs = [int(value) for value in re.findall(r"\[(\d+)\]", summary)]
        if any(index >= len(sources) for index in refs):
            raise ValueError("Unresolvable source citation")
        if sources and not summary.strip():
            raise ValueError("Missing summary")
    except (ValueError, TypeError, KeyError, AttributeError):
        raise MapsPlacesError("Maps Experience agent tools returned invalid or incomplete source data.", "invalid_response") from None

    # No data persistence, no coordinates or visualization token needed for CLI.
    return MapsPlacesResponse(
        status="ok" if sources else "no_results",
        retrieved_at=datetime.now(timezone.utc),
        summary=summary if sources else "",
        sources=sources,
        limitations=[
            "Place results are preliminary; verify amenities, hours and accessibility.",
            "No live hotel room inventory, booking or date-specific prices.",
        ],
    )