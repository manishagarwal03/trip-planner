"""Explicit live lookups in the conversation UI, outside the LLM and Flow state.

The user supplies public lookup inputs; provider response data is returned only
to the requesting UI. Counters survive conversation reset. No retries/storage.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import re
import shlex
from time import perf_counter
from threading import Lock

from pydantic import ValidationError

from trip_planner.models.conversation import Capability
from trip_planner.services.flight_search import FlightSearchInput, FlightSearchError, search_flights
from trip_planner.services.maps_places import MapsPlacesInput, MapsPlacesError, search_places
from trip_planner.services.maps_route import MapsRouteInput, MapsRouteError, compute_route
from trip_planner.services.maps_route_matrix import (
    MapsRouteMatrixInput, MapsRouteMatrixError, compute_route_matrix,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Do not echo user-provided arguments into errors/metrics.
        raise ValueError("Invalid lookup arguments. Use /lookup-help for examples.")


@dataclass(frozen=True)
class Lookup:
    kind: str
    params: object
    action: Capability


HELP = """Live public lookup debug commands (no LLM; separate from trip reports):
/places "Family-friendly hotels in Tbilisi, Georgia"
/route "Tbilisi, Georgia" "Stepantsminda, Georgia" --mode DRIVE
/matrix "Rike Park, Tbilisi, Georgia" "Liberty Square, Tbilisi, Georgia" --mode WALK
/flights DXB TBS 2027-02-15 --return-date 2027-02-19 --adults 2 --children 1 --nonstop-only --max-journey-minutes 240

Natural-language requests are routed by the Concierge, for example:
How long does it take to drive from Tbilisi, Georgia to Stepantsminda, Georgia?
Find family-friendly hotels in Tbilisi, Georgia.
Show live round-trip flights from DXB to TBS with confirmed travel dates and traveller counts.

Use public locations only. Flights need explicit airport codes, dates and counts.
Explicit lookups do not modify saved trip context or relax its constraints;
specify applicable constraints in the lookup itself.
"""


def parse_lookup(message: str) -> Lookup | None:
    """Parse explicit developer commands; all natural language goes to the Concierge."""
    message = message.strip()
    command = message.split(maxsplit=1)[0].lower() if message else ""
    if command not in {"/places", "/route", "/matrix", "/flights"}:
        return None
    args = shlex.split(message)[1:]
    parser = _Parser(add_help=False, allow_abbrev=False)
    if command == "/places":
        parser.add_argument("query")
        parser.add_argument("--max-results", type=int, default=3)
        values = vars(parser.parse_args(args))
        return Lookup("places", MapsPlacesInput(**values),
                      Capability.HOTEL if re.search(r"\bhotels?\b", values["query"], re.I) else Capability.ITINERARY)
    if command in {"/route", "/matrix"}:
        parser.add_argument("--mode", choices=["DRIVE", "WALK", "TRANSIT", "BICYCLE"], default="DRIVE", dest="travel_mode")
        if command == "/route":
            parser.add_argument("origin")
            parser.add_argument("destination")
            return Lookup("route", MapsRouteInput(**vars(parser.parse_args(args))), Capability.TRANSPORT)
        parser.add_argument("origins", nargs="+")
        return Lookup("matrix", MapsRouteMatrixInput(**vars(parser.parse_args(args))), Capability.ITINERARY)
    parser.add_argument("origin")
    parser.add_argument("destination")
    parser.add_argument("departure_date")
    parser.add_argument("--return-date")
    parser.add_argument("--adults", type=int, required=True)
    parser.add_argument("--children", type=int, required=True)
    parser.add_argument("--infants", type=int, default=0)
    parser.add_argument("--nonstop-only", action="store_true")
    parser.add_argument("--max-journey-minutes", type=int)
    parser.add_argument("--currency", default="AED")
    return Lookup("flights", FlightSearchInput(**vars(parser.parse_args(args))), Capability.TRANSPORT)


def _render_places(result):
    if result.status != "ok":
        return "Google Maps: no places returned. Try a narrower public search."
    lines = ["Google Maps — AI-generated place summary", result.summary, "Google Maps sources"]
    for source in result.sources:
        lines.append(f"[{source.index}] {source.attribution}: {source.place_url}")
        if source.attribution_url:
            lines.append(f"Attribution: {source.attribution_url}")
        if source.reviews_url:
            lines.append(f"Reviews: {source.reviews_url}")
    lines.extend(result.limitations)
    return "\n\n".join(lines)


def _render_route(result):
    lines = [f"### Route estimate — {result.travel_mode}", f"**From:** {result.origin}", f"**To:** {result.destination}"]
    if result.status == "ok" and result.distance_meters is not None and result.duration_seconds is not None:
        lines.extend([f"**Distance:** {result.distance_meters / 1000:.2f} km",
                      f"**Estimated travel time:** {result.duration_seconds / 60:.1f} minutes"])
    else:
        lines.append(f"No reliable estimate returned ({result.status}).")
    return "\n".join(lines + ["Source: Google Maps", "Notes:"] + [f"- {w}" for w in result.warnings])


def _render_matrix(result):
    lines = ["Google Maps — directed travel time in minutes",
             "Origins (rows) / destinations (columns); — means unavailable."]
    lines.append("        " + " ".join(f"D{i+1:>5}" for i in range(len(result.destinations))))
    for i, row in enumerate(result.duration_seconds):
        cells = [f"{v / 60:6.1f}" if v is not None else "     —" for v in row]
        lines.append(f"O{i+1:>2}     " + " ".join(cells))
    lines.extend(f"O{i+1}: {place}" for i, place in enumerate(result.origins))
    lines.extend(f"D{i+1}: {place}" for i, place in enumerate(result.destinations))
    return "\n".join(lines + result.warnings)


def _render_flights(result):
    p = result.request
    lines = [f"### Flight options: {p.origin} → {p.destination}",
             f"**Departure:** {p.departure_date}" + (f" | **Return:** {p.return_date}" if p.return_date else " | One way"),
             f"**Travellers:** {p.adults} adults, {p.children} children, {p.infants} infants",
             f"**Matching itineraries:** {result.matching_count}; showing {len(result.options)}.",
             f"**Source:** FlightAPI | Retrieved: {result.retrieved_at.isoformat()}"]
    if not result.options:
        lines.append("No matching itinerary was returned. This does not prove that no flight exists.")
    for i, option in enumerate(result.options, 1):
        lines.append(f"\n#### Option {i} — {option.reported_price} {p.currency} (provider-reported fare)")
        for j, leg in enumerate(option.legs):
            label = "Outbound" if j == 0 else "Return"
            lines.append(f"- **{label}:** {leg.origin_airport or '?'} → {leg.destination_airport or '?'} | "
                         f"{leg.departure_local:%Y-%m-%d %H:%M} – {leg.arrival_local:%Y-%m-%d %H:%M} (local) | "
                         f"{leg.duration_minutes // 60}h {leg.duration_minutes % 60:02d}m | "
                         f"{leg.stops} stops | " + ", ".join(leg.carriers + leg.flight_numbers))
    return "\n".join(lines + ["\n**Important notes**"] + [f"- {note}" for note in result.limitations])


class DirectLookupSession:
    """One UI session's cost ceiling; no provider response is stored in this object."""
    def __init__(self, flight_limit=0, maps_limit=5, matrix_element_limit=25):
        if not 0 <= flight_limit <= 9 or maps_limit < 0 or matrix_element_limit < 0:
            raise ValueError("Invalid lookup limits")
        self.flight_limit = flight_limit
        self.maps_limit = maps_limit
        self.matrix_element_limit = matrix_element_limit
        self.calls = Counter()
        self.denied = Counter()
        self.matrix_elements = 0
        self._lock = Lock()

    def available_tools(self):
        """Only expose lookups with remaining session budgets to the Concierge."""
        tools = []
        if sum(self.calls[k] for k in ("places", "route", "matrix")) < self.maps_limit:
            tools.extend(["places", "route"])
            if self.matrix_elements + 4 <= self.matrix_element_limit:
                tools.append("matrix")
        if self.calls["flights"] < self.flight_limit:
            tools.append("flights")
        return tools

    def metrics(self):
        return {"calls": dict(self.calls), "denied": dict(self.denied),
                "flight_limit": self.flight_limit,
                "estimated_flight_credits": self.calls["flights"] * 2,
                "maps_limit": self.maps_limit, "matrix_elements": self.matrix_elements,
                "matrix_element_limit": self.matrix_element_limit}

    def reserve(self, kind: str, elements: int = 0) -> bool:
        """Shared attempt budget for direct and specialist calls; never refund retries."""
        if kind not in {"places", "route", "matrix", "flights"} or elements < 0:
            raise ValueError("Invalid lookup budget request")
        with self._lock:
            maps_used = sum(self.calls[k] for k in ("places", "route", "matrix"))
            denied = (self.calls[kind] >= self.flight_limit if kind == "flights"
                      else maps_used >= self.maps_limit or self.matrix_elements + elements > self.matrix_element_limit)
            if denied:
                self.denied[kind] += 1
                return False
            self.calls[kind] += 1
            self.matrix_elements += elements
            return True

    def execute(self, request: Lookup):
        started = perf_counter()
        kind, p = request.kind, request.params
        elements = len(p.origins) * len(p.destinations or p.origins) if kind == "matrix" else 0
        if not self.reserve(kind, elements):
            return "Lookup unavailable: session budget exhausted or not enabled.", {
                "stage": f"direct_{kind}", "status": "denied", "elapsed_seconds": 0,
                "provider_attempts": 0, "token_usage": {}, **self.metrics()}
        try:
            if kind == "places":
                result = search_places(p.query, p.max_results)
                reply = _render_places(result)
            elif kind == "route":
                result = compute_route(p.origin, p.destination, p.travel_mode)
                reply = _render_route(result)
            elif kind == "matrix":
                result = compute_route_matrix(p.origins, p.destinations, p.travel_mode)
                reply = _render_matrix(result)
            else:
                result = search_flights(p)
                reply = _render_flights(result)
            status = result.status
        except (MapsPlacesError, MapsRouteError, MapsRouteMatrixError, FlightSearchError, ValidationError):
            reply = "Live lookup failed or returned invalid data. No estimate was invented; no automatic retry."
            status = "error"
        return reply, {"stage": f"direct_{kind}", "status": status,
                       "elapsed_seconds": round(perf_counter() - started, 3),
                       "provider_attempts": 1, "token_usage": {}, **self.metrics()}