"""CrewAI flight search adapter; not registered with conversational crews yet."""
import json
from datetime import date
from crewai.tools import BaseTool
from pydantic import BaseModel, ValidationError
from trip_planner.services.flight_search import (
    CabinClass, FlightSearchInput, FlightSearchError, search_flights,
)

class FlightSearchTool(BaseTool):
    name: str = "flight_search"
    description: str = (
        "Compare date-specific flight prices using FlightAPI. Requires known IATA airport "
        "codes, confirmed departure date and traveller counts; optional return date. "
        "Do not invent dates or codes. Filters nonstop and maximum elapsed journey minutes "
        "in both directions. Reports a limited fare snapshot, not booked or guaranteed flights. "
        "Do not use for undated destination discovery or assume missing route evidence."
    )
    args_schema: type[BaseModel] = FlightSearchInput

    def _run(
        self, origin: str, destination: str, departure_date: date,
        return_date: date | None = None, adults: int = 1, children: int = 0,
        infants: int = 0, cabin_class: CabinClass = "Economy", currency: str = "AED",
        nonstop_only: bool = False, max_journey_minutes: int | None = None,
        max_results: int = 3,
    ) -> str:
        try:
            params = FlightSearchInput(**{k: v for k, v in locals().items() if k != "self"})
            return search_flights(params).model_dump_json()
        except FlightSearchError as exc:
            return json.dumps({"status": "error", "error": str(exc)})
        except ValidationError:
            return json.dumps({"status": "error", "error": "Invalid flight search arguments."})
