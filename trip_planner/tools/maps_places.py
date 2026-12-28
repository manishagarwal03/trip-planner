"""CrewAI-compatible adapter, deliberately not registered with live crews yet."""
import json
import logging

from crewai.tools import BaseTool
from pydantic import BaseModel, ValidationError

from trip_planner.services.maps_places import MapsPlacesError, MapsPlacesInput, search_places

logger = logging.getLogger(__name__)


class MapsPlacesTool(BaseTool):
    name: str = "maps_places"
    description: str = (
        "Find public hotels, attractions, restaurants or other places using Google Maps "
        "Experience agent tools. Supply a concise search with city and country. Return "
        "up to five places, with their provider summary and original source links. "
        "Keep source indices and Google Maps attribution; never infer verified "
        "hotel availability, prices or missing amenities. Use only after the "
        "application has approved the model's data handling; do not persist content."
    )
    args_schema: type[BaseModel] = MapsPlacesInput

    def _run(self, query: str, max_results: int = 3) -> str:
        logger.info("maps_places called (max_results=%s)", max_results)
        try:
            result = search_places(query, max_results)
        except (MapsPlacesError, ValidationError) as exc:
            message = str(exc) if isinstance(exc, MapsPlacesError) else "Invalid place search arguments."
            logger.warning("maps_places failed: %s", message)
            return json.dumps({"status": "error", "error": message})
        logger.info("maps_places status=%s count=%s", result.status, len(result.sources))
        return result.model_dump_json()
