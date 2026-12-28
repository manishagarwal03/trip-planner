"""CrewAI adapter tests with a mocked provider."""
import json
from datetime import datetime, timezone
from unittest.mock import patch

from trip_planner.services.maps_places import MapsPlacesError, MapsPlacesResponse
from trip_planner.tools.maps_places import MapsPlacesTool

def test_tool_returns_typed_result():
    sample = MapsPlacesResponse(status="no_results", retrieved_at=datetime.now(timezone.utc), summary="")
    with patch("trip_planner.tools.maps_places.search_places", return_value=sample) as lookup:
        assert json.loads(MapsPlacesTool()._run("hotel in Tbilisi"))["status"] == "no_results"
        lookup.assert_called_once_with("hotel in Tbilisi", 3)

def test_tool_handles_provider_error():
    with patch("trip_planner.tools.maps_places.search_places", side_effect=MapsPlacesError("HTTP 403")):
        assert json.loads(MapsPlacesTool()._run("hotel in Tbilisi"))["status"] == "error"
