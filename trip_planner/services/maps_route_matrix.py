"""Bounded Google Routes matrix; direct lookup, no caching or LLM."""
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, field_validator

from trip_planner.config.settings import get_settings
from trip_planner.services.maps_route import TravelMode

ENDPOINT = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
FIELD_MASK = "originIndex,destinationIndex,status,condition,distanceMeters,duration,fallbackInfo"
MAX_LOCATIONS = 5
MAX_ELEMENTS = 25
MAX_BYTES = 1024 * 1024
Place = Annotated[str, Field(min_length=1, max_length=300)]
CellStatus = Literal["ok", "no_route", "provider_error", "missing", "invalid", "fallback"]


class MapsRouteMatrixInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    origins: list[Place] = Field(min_length=1, max_length=MAX_LOCATIONS,
                                 description="Public places with city and country, in input order.")
    destinations: list[Place] | None = Field(default=None, min_length=1, max_length=MAX_LOCATIONS,
                                             description="Omit for a square matrix over origins.")
    travel_mode: TravelMode = "DRIVE"

    @field_validator("origins", "destinations")
    @classmethod
    def distinct_places(cls, values):
        if values is not None and len({v.casefold() for v in values}) != len(values):
            raise ValueError("Duplicate locations within an axis.")
        return values


class MapsRouteMatrixResponse(BaseModel):
    status: Literal["ok", "partial", "no_usable_routes"]
    provider: Literal["google_maps"] = "google_maps"
    attribution: str = "Google Maps"
    retrieved_at: datetime
    origins: list[str]
    destinations: list[str]
    travel_mode: TravelMode
    routing_preference: Literal["TRAFFIC_UNAWARE"] | None = None
    requested_elements: int
    received_elements: int
    usable_elements: int
    # Axes follow input ordering: row = origin, column = destination.
    duration_seconds: list[list[int | None]]
    distance_meters: list[list[int | None]]
    cell_status: list[list[CellStatus]]
    warnings: list[str]


class MapsRouteMatrixError(RuntimeError):
    """Sanitized provider failure."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch(request):
    try:
        with build_opener(_NoRedirect()).open(request, timeout=20) as response:
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise MapsRouteMatrixError("Google Routes matrix response exceeded size limit.")
        return json.loads(raw)
    except HTTPError as exc:
        raise MapsRouteMatrixError(f"Google Routes matrix returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError):
        raise MapsRouteMatrixError("Google Routes matrix connection failed or timed out.") from None
    except (ValueError, UnicodeError):
        raise MapsRouteMatrixError("Google Routes matrix returned invalid JSON.") from None


def _index_pair(element, n, m):
    # Proto JSON can omit zero-valued scalar indices; zero is their default.
    i, j = element.get("originIndex", 0), element.get("destinationIndex", 0)
    if type(i) is not int or type(j) is not int or not 0 <= i < n or not 0 <= j < m:
        raise MapsRouteMatrixError("Google Routes matrix returned invalid element indices.")
    return i, j


def _parse_cell(element, same_place):
    status = element.get("status", {})
    if not isinstance(status, dict) or type(status.get("code", 0)) is not int:
        return "invalid", None, None
    if status.get("code", 0) != 0:
        return "provider_error", None, None
    if element.get("condition") == "ROUTE_NOT_FOUND":
        return "no_route", None, None
    if element.get("condition") != "ROUTE_EXISTS":
        return "invalid", None, None
    if element.get("fallbackInfo"):
        # Don't treat alternate computation preferences as the requested estimate.
        return "fallback", None, None
    # Zero distance can be omitted by protobuf serialization. Only interpret
    # an omitted distance as zero for the exact same requested place.
    distance = element.get("distanceMeters", 0 if same_place else None)
    duration = element.get("duration")
    if (type(distance) is not int or distance < 0
            or not isinstance(duration, str)
            or not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,9})?s", duration)):
        return "invalid", None, None
    if not same_place and (distance == 0 or Decimal(duration[:-1]) == 0):
        # Distinct requested names resolving to the same place may be ambiguous.
        return "invalid", None, None
    seconds = int(Decimal(duration[:-1]).to_integral_value(rounding=ROUND_CEILING))
    return "ok", seconds, distance


def compute_route_matrix(
    origins: list[str],
    destinations: list[str] | None = None,
    travel_mode: TravelMode = "DRIVE",
) -> MapsRouteMatrixResponse:
    """One directed matrix request, with per-cell status and no invented routes."""
    params = MapsRouteMatrixInput(origins=origins, destinations=destinations,
                                 travel_mode=travel_mode)
    destinations = params.destinations if params.destinations is not None else params.origins
    n, m = len(params.origins), len(destinations)
    if n * m > MAX_ELEMENTS:
        raise MapsRouteMatrixError("Matrix exceeds the application element budget.")
    try:
        key = get_settings().get_api_key("google_maps")
    except ValueError:
        raise MapsRouteMatrixError("GOOGLE_MAPS_API_KEY is not configured.") from None

    payload = {
        "origins": [{"waypoint": {"address": place}} for place in params.origins],
        "destinations": [{"waypoint": {"address": place}} for place in destinations],
        "travelMode": params.travel_mode,
    }
    if params.travel_mode == "DRIVE":
        payload["routingPreference"] = "TRAFFIC_UNAWARE"
    request = Request(
        ENDPOINT, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": key,
                 "X-Goog-FieldMask": FIELD_MASK}, method="POST",
    )
    data = _fetch(request)
    if not isinstance(data, list) or len(data) > MAX_ELEMENTS:
        raise MapsRouteMatrixError("Google Routes matrix returned an unsupported response.")

    statuses = [["missing" for _ in range(m)] for _ in range(n)]
    durations = [[None for _ in range(m)] for _ in range(n)]
    distances = [[None for _ in range(m)] for _ in range(n)]
    seen = set()
    for element in data:
        if not isinstance(element, dict):
            raise MapsRouteMatrixError("Google Routes matrix returned an invalid element.")
        i, j = _index_pair(element, n, m)
        if (i, j) in seen:
            # Ambiguous duplicates must never overwrite an otherwise valid cell.
            statuses[i][j], durations[i][j], distances[i][j] = "invalid", None, None
            continue
        seen.add((i, j))
        status, seconds, meters = _parse_cell(element, params.origins[i] == destinations[j])
        statuses[i][j], durations[i][j], distances[i][j] = status, seconds, meters

    usable = sum(cell == "ok" for row in statuses for cell in row)
    warnings = [
        "Google Maps estimates; the requested addresses are not independently geocoded by this tool.",
        "Directions are independent: do not assume A to B equals B to A.",
        "Null cells are unavailable or invalid, not zero-distance journeys.",
        "Route estimates exclude time spent visiting places, parking and other itinerary buffers.",
        "A returned route does not establish road safety, legal access or rental permission.",
    ]
    if params.travel_mode == "DRIVE":
        warnings.append("Driving estimates exclude live traffic.")
    elif params.travel_mode == "TRANSIT":
        warnings.append("Transit estimate uses current request time, not a future travel date.")
    else:
        warnings.append("Walking and cycling routes may have missing or unsuitable paths.")
    if usable < n * m:
        warnings.append("Some pairs could not be validated; do not use them in itinerary sequencing.")
    return MapsRouteMatrixResponse(
        status="ok" if usable == n * m else ("partial" if usable else "no_usable_routes"),
        retrieved_at=datetime.now(timezone.utc), origins=params.origins,
        destinations=destinations, travel_mode=params.travel_mode,
        routing_preference=payload.get("routingPreference"), requested_elements=n * m,
        received_elements=len(data), usable_elements=usable, duration_seconds=durations,
        distance_meters=distances, cell_status=statuses, warnings=warnings,
    )