"""CrewAI wrappers for the shared provider research session."""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from trip_planner.services.flight_search import FlightSearchInput
from trip_planner.services.live_research import LiveResearchSession
from trip_planner.services.maps_places import MapsPlacesInput
from trip_planner.services.maps_route import MapsRouteInput, TravelMode
from typing import Literal


class AgentFlightInput(FlightSearchInput):
    trip_type: Literal["one_way", "round_trip"]
    adults: int = Field(ge=1, le=9)
    children: int = Field(ge=0, le=8)


class _LiveTool(BaseTool):
    _live: LiveResearchSession = PrivateAttr()

    def __deepcopy__(self, memo=None):
        # CrewAI copies tools; preserve shared budget/ledger/lock.
        if memo is not None:
            memo[id(self)] = self
        return self


class AgentPlacesTool(_LiveTool):
    name: str = "maps_experience_places"
    description: str = (
        "Find public hotels, attractions or restaurants matching a focused city-specific query. "
        "Use only when it materially helps the current request. Retain source evidence IDs; "
        "verify amenities and dates; no hotel inventory or live prices. Never send private data."
    )
    args_schema: type[BaseModel] = MapsPlacesInput

    def _run(self, query: str, max_results: int = 3):
        return self._live.research.model_payload("places", self._live.places(query, max_results))


class AgentRouteTool(_LiveTool):
    name: str = "maps_experience_route"
    description: str = (
        "Retrieve one Google Maps Experience travel-time and distance estimate between two "
        "public places (include city and country), using DRIVE, WALK, BICYCLE or TRANSIT. "
        "No route matrix, traffic-aware estimate, legal access, safety or rental guarantees. "
        "Use relevant route estimates only; cite returned evidence IDs and warnings."
    )
    args_schema: type[BaseModel] = MapsRouteInput

    def _run(self, origin: str, destination: str, travel_mode: TravelMode = "DRIVE"):
        return self._live.research.model_payload("route", self._live.route(origin, destination, travel_mode))


class AgentFlightTool(_LiveTool):
    name: str = "flight_search"
    description: str = (
        "Retrieve date-specific flight fare snapshots from FlightAPI. Only call for a "
        "material flight lookup when the user has confirmed both IATA codes, dates, "
        "one-way or round-trip, adult and child counts. Do not invent missing details. "
        "Respect nonstop and max journey limits. No more than three returned options. "
        "Provider-reported price is not guaranteed or verified as inclusive; never infer a booking."
    )
    args_schema: type[BaseModel] = AgentFlightInput

    def _run(self, origin: str, destination: str, departure_date: str,
             trip_type: str, adults: int, children: int, return_date: str | None = None,
             infants: int = 0, cabin_class: str = "Economy", currency: str = "AED",
             nonstop_only: bool = False, max_journey_minutes: int | None = None,
             max_results: int = 3):
        return self._live.research.model_payload("flights", self._live.flights(dict(
            origin=origin, destination=destination, departure_date=departure_date,
            trip_type=trip_type, adults=adults, children=children, return_date=return_date,
            infants=infants, cabin_class=cabin_class, currency=currency,
            nonstop_only=nonstop_only, max_journey_minutes=max_journey_minutes,
            max_results=max_results)))


def build_live_tools(live):
    if live is None:
        return []
    tools = []
    for kind, cls in (("places", AgentPlacesTool), ("route", AgentRouteTool),
                      ("flights", AgentFlightTool)):
        if (live.limits.get(kind) and (live.research.recovery_allowed is None
                                      or kind in live.research.recovery_allowed)):
            tool = cls()
            tool._live = live
            tools.append(tool)
    return tools