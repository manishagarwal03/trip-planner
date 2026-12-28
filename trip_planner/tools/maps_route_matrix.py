"""CrewAI adapter; not registered with live crews yet."""
import json
from crewai.tools import BaseTool
from pydantic import BaseModel, ValidationError

from trip_planner.services.maps_route_matrix import (
    MapsRouteMatrixError, MapsRouteMatrixInput, TravelMode, compute_route_matrix,
)


class MapsRouteMatrixTool(BaseTool):
    name: str = "maps_route_matrix"
    description: str = (
        "Get a Google Maps directed travel-time and distance matrix for shortlisted public "
        "locations, with city and country. Supply up to five origins and five destinations; "
        "omit destinations for a square matrix over the same places. A request uses up to "
        "25 billable elements. Rows are origins, columns destinations. Null is unavailable, "
        "never zero. Use one mode per request: DRIVE, WALK, TRANSIT or BICYCLE. "
        "Driving excludes live traffic; transit uses current request time. This does not "
        "optimize an itinerary or verify access, opening hours or road safety. "
        "Use only after approved Google Maps data handling; retain attribution and warnings."
    )
    args_schema: type[BaseModel] = MapsRouteMatrixInput

    def _run(self, origins: list[str], destinations: list[str] | None = None,
             travel_mode: TravelMode = "DRIVE") -> str:
        try:
            return compute_route_matrix(origins, destinations, travel_mode).model_dump_json()
        except MapsRouteMatrixError as exc:
            return json.dumps({"status": "error", "error": str(exc)})
        except ValidationError:
            return json.dumps({"status": "error", "error": "Invalid matrix arguments."})