"""Agent-compatible Maps Experience computeRoutes REST API (Essentials only)."""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import json
import re
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from pydantic import BaseModel, Field

from trip_planner.config.settings import get_settings
from trip_planner.services.maps_route import MapsRouteInput, TravelMode

ENDPOINT = "https://mapstools.googleapis.com/v1:computeRoutes"


class MapsExperienceRouteError(RuntimeError):
    """Sanitized Maps route provider failure."""
    def __init__(self, message, code="provider_error", http_status=None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status



class MapsExperienceRouteResponse(BaseModel):
    status: Literal["ok", "no_route"]
    provider: Literal["google_maps_experience"] = "google_maps_experience"
    retrieved_at: datetime
    origin: str
    destination: str
    travel_mode: TravelMode
    distance_meters: int | None = Field(default=None, ge=0)
    duration_seconds: int | None = Field(default=None, ge=0)
    attribution: str = "Google Maps"
    attribution_url: str | None = None
    request_link: str
    warnings: list[str]


def compute_experience_route(origin: str, destination: str,
                             travel_mode: TravelMode = "DRIVE") -> MapsExperienceRouteResponse:
    p = MapsRouteInput(origin=origin, destination=destination, travel_mode=travel_mode)
    try:
        key = get_settings().get_api_key("google_maps")
    except ValueError:
        raise MapsExperienceRouteError("Google Maps credential not configured.", "missing_credentials") from None
    request = Request(ENDPOINT, method="POST",
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": key},
        data=json.dumps({"origin": {"address": p.origin},
                         "destination": {"address": p.destination},
                         "travelMode": p.travel_mode,
                         "computeAlternativeRoutes": False,
                         "includePolyline": False}).encode("utf-8"))
    try:
        with urlopen(request, timeout=25) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise MapsExperienceRouteError(f"Maps Experience route HTTP {exc.code}.", "http_error", exc.code) from None
    except (URLError, OSError, TimeoutError, ValueError, UnicodeError):
        raise MapsExperienceRouteError("Maps Experience route unavailable.", "connection_or_timeout") from None
    warnings = ["Route estimate only; verify the matched locations.",
                "Routing does not establish legal access, rental permission or safety."]
    if p.travel_mode == "DRIVE":
        warnings.append("Driving estimate excludes live traffic.")
    if p.travel_mode == "TRANSIT":
        warnings.append("Transit estimate is for request time, not your future travel date.")
    if p.travel_mode == "WALK":
        warnings.append("Walking routes are in beta and may omit sidewalks or pedestrian paths.")
    # This link is generated from user/tool input, not advertised as a provider-returned source.
    mode = {"DRIVE": "driving", "WALK": "walking", "TRANSIT": "transit", "BICYCLE": "bicycling"}[p.travel_mode]
    link = "https://www.google.com/maps/dir/?" + urlencode(
        {"api": 1, "origin": p.origin, "destination": p.destination, "travelmode": mode})
    common = dict(retrieved_at=datetime.now(timezone.utc), origin=p.origin,
                  destination=p.destination, travel_mode=p.travel_mode, request_link=link,
                  warnings=warnings)
    try:
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("Malformed response")
        routes = data.get("routes", [])
        if not isinstance(routes, list) or len(routes) > 1:
            raise ValueError("Unexpected route count")
        if not routes:
            return MapsExperienceRouteResponse(status="no_route", **common)
        route = routes[0]
        distance, duration = route["distanceMeters"], route["duration"]
        if type(distance) is not int or distance < 0 or not isinstance(duration, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,9})?s", duration):
            raise ValueError("Invalid route values")
        attr = route["attribution"]
        title, source = attr["title"], attr.get("url")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Attribution missing")
        if source:
            parsed = urlsplit(source)
            if (parsed.scheme != "https" or parsed.hostname not in
                {"www.google.com", "google.com", "maps.google.com", "maps.app.goo.gl"}
                or parsed.username or parsed.password):
                raise ValueError("Invalid attribution URL")
        return MapsExperienceRouteResponse(status="ok", distance_meters=distance,
            duration_seconds=int(Decimal(duration[:-1]).to_integral_value(rounding=ROUND_CEILING)),
            attribution=title, attribution_url=source, **common)
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
        raise MapsExperienceRouteError("Invalid route response or attribution.", "invalid_response") from None
