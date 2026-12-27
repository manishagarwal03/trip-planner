"""CrewAI adapter for Google Maps route lookup."""

import json
import logging

from crewai.tools import BaseTool
from pydantic import BaseModel, ValidationError

from trip_planner.services.maps_route import (
    MapsRouteError,
    MapsRouteInput,
    TravelMode,
    compute_route,
)

logger = logging.getLogger(__name__)

class MapsRouteTool(BaseTool):
    name: str = "maps_route"
    description: str = (
        "Retrieve a Google Maps route distance and estimated journey duration "
        "between two public locations, for driving, walking, cycling, or transit. "
        "Provide unambiguous place names with city and country, and a travel mode. "
        "Use for airport transfers, intercity land routes, or local travel. "
        "Do not use for flights. Driving estimates do not include live traffic; "
        "transit estimates use the request time, not a specified future date. "
        "Check the returned status and warnings. Never infer a road is safe, "
        "legally accessible, or permitted by a rental contract from routing alone. "
        "Do not send private addresses or sensitive personal data. Attribute "
        "results to Google Maps and retain applicable route warnings in the answer."
    )
    args_schema: type[BaseModel] = MapsRouteInput

    def _run(
        self, origin: str, destination: str, travel_mode: TravelMode = "DRIVE",
    ) -> str:
        logger.info("maps_route called (travel_mode=%s)", travel_mode)
        try:
            result = compute_route(origin, destination, travel_mode)
        except (MapsRouteError, ValidationError) as exc:
            message = str(exc) if isinstance(exc, MapsRouteError) else "Invalid route arguments."
            logger.warning("maps_route failed: %s", message)
            return json.dumps({"status": "error", "error": message})

        logger.info("maps_route returned status=%s", result.status)
        return result.model_dump_json()
