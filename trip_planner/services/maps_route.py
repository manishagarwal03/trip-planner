"""Basic Google Maps route lookup, independent of CrewAI."""

import json
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from trip_planner.config.settings import get_settings


TravelMode = Literal["DRIVE", "WALK", "TRANSIT", "BICYCLE"]
ROUTES_ENDPOINT = "https://routes.googleapis.com/directions/v2:computeRoutes"
FIELD_MASK = ",".join((
    "routes.distanceMeters",
    "routes.duration",
    "routes.warnings",
    "geocodingResults.origin",
    "geocodingResults.destination",
))


class MapsRouteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    origin: str = Field(
        min_length=1, max_length=300,
        description="Public starting place or address; include city and country.",
    )
    destination: str = Field(
        min_length=1, max_length=300,
        description="Public destination or address; include city and country.",
    )
    travel_mode: TravelMode = Field(
        default="DRIVE", description="DRIVE, WALK, TRANSIT, or BICYCLE.",
    )


class GeocodedLocation(BaseModel):
    place_id: str | None = None
    partial_match: bool = False
    types: list[str] = Field(default_factory=list)


class MapsRouteResponse(BaseModel):
    status: Literal["ok", "partial_match", "no_route"]
    provider: Literal["google_maps"] = "google_maps"
    attribution: str = "Google Maps"
    retrieved_at: datetime
    origin: str
    destination: str
    travel_mode: TravelMode
    distance_meters: int | None = Field(default=None, ge=0)
    duration_seconds: int | None = Field(default=None, ge=0)
    routing_preference: Literal["TRAFFIC_UNAWARE"] | None = None
    origin_match: GeocodedLocation | None = None
    destination_match: GeocodedLocation | None = None
    warnings: list[str] = Field(default_factory=list)


class MapsRouteError(RuntimeError):
    """Route lookup failed; no fallback estimate is invented."""


class _ProviderRoute(BaseModel):
    distanceMeters: int = Field(ge=0, strict=True)
    duration: str = Field(pattern=r"^[0-9]+(?:\.[0-9]{1,9})?s$")
    warnings: list[str] = Field(default_factory=list)


class _GeocoderStatus(BaseModel):
    code: int = 0


class _ProviderWaypoint(BaseModel):
    placeId: str | None = None
    partialMatch: bool = False
    type: list[str] = Field(default_factory=list)
    geocoderStatus: _GeocoderStatus | None = None


class _ProviderGeocoding(BaseModel):
    origin: _ProviderWaypoint | None = None
    destination: _ProviderWaypoint | None = None


class _ProviderResponse(BaseModel):
    routes: list[_ProviderRoute] = Field(default_factory=list)
    geocodingResults: _ProviderGeocoding | None = None


def _location_match(
    waypoint: _ProviderWaypoint | None,
) -> GeocodedLocation | None:
    if waypoint is None:
        return None
    if waypoint.geocoderStatus is not None and waypoint.geocoderStatus.code != 0:
        raise MapsRouteError("Google Maps could not resolve a requested location.")
    return GeocodedLocation(
        place_id=waypoint.placeId,
        partial_match=waypoint.partialMatch,
        types=waypoint.type,
    )


def compute_route(
    origin: str,
    destination: str,
    travel_mode: TravelMode = "DRIVE",
) -> MapsRouteResponse:
    """Compute one route estimate. No live traffic, tolls or booking guarantees."""
    params = MapsRouteInput(
        origin=origin, destination=destination, travel_mode=travel_mode,
    )
    try:
        key = get_settings().get_api_key("google_maps")
    except ValueError:
        raise MapsRouteError("GOOGLE_MAPS_API_KEY is not configured.") from None

    payload = {
        "languageCode": "en",
        "origin": {"address": params.origin},
        "destination": {"address": params.destination},
        "travelMode": params.travel_mode,
        "computeAlternativeRoutes": False,
    }
    # Routing preference is valid for driving but not the other modes.
    if params.travel_mode == "DRIVE":
        payload["routingPreference"] = "TRAFFIC_UNAWARE"

    request = Request(
        ROUTES_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": key,
            "X-Goog-FieldMask": FIELD_MASK,
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=20) as response:
            data = json.load(response)
    except HTTPError as exc:
        # Keep provider bodies (which may include sensitive information) private.
        raise MapsRouteError(f"Google Routes API returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError):
        raise MapsRouteError("Google Routes API connection failed or timed out.") from None
    except (ValueError, UnicodeError):
        raise MapsRouteError("Google Routes API returned invalid JSON.") from None

    try:
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("Unexpected response")
        parsed = _ProviderResponse.model_validate(data)
    except (ValueError, ValidationError):
        raise MapsRouteError("Google Routes API returned invalid route data.") from None

    geocoding = parsed.geocodingResults
    origin_match = _location_match(geocoding.origin if geocoding else None)
    destination_match = _location_match(geocoding.destination if geocoding else None)
    warnings = []
    partial = any(
        match is not None and match.partial_match
        for match in (origin_match, destination_match)
    )
    if partial:
        warnings.append("At least one address was only partially matched; confirm the location.")
    if origin_match is None or destination_match is None:
        warnings.append("Address match details were not available for both locations.")
    if params.travel_mode == "DRIVE":
        warnings.append("Driving duration excludes live traffic.")
    elif params.travel_mode == "TRANSIT":
        warnings.append(
            "Transit estimate uses the current request time, not a future travel date."
        )
    else:
        warnings.append(
            "Walking and cycling routes may have missing or unsuitable paths."
        )

    shared = dict(
        **params.model_dump(),
        retrieved_at=datetime.now(timezone.utc),
        routing_preference=payload.get("routingPreference"),
        origin_match=origin_match,
        destination_match=destination_match,
    )
    if not parsed.routes:
        warnings.append("No route returned for the requested mode; availability is unconfirmed.")
        return MapsRouteResponse(status="no_route", warnings=warnings, **shared)

    route = parsed.routes[0]
    # Protobuf duration is a string such as '152s' or '152.25s'.
    duration_seconds = int(
        Decimal(route.duration[:-1]).to_integral_value(rounding=ROUND_CEILING)
    )
    warnings.extend(route.warnings)
    warnings.append("A returned route does not establish legal access, road safety or rental permission.")
    return MapsRouteResponse(
        status="partial_match" if partial else "ok",
        distance_meters=route.distanceMeters,
        duration_seconds=duration_seconds,
        warnings=warnings,
        **shared,
    )