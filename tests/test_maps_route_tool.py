import json
from datetime import datetime, timezone
from unittest.mock import patch

from trip_planner.services.maps_route import (
    MapsRouteError, MapsRouteInput, MapsRouteResponse,
)
from trip_planner.tools.maps_route import MapsRouteTool


def test_tool_schema():
    tool = MapsRouteTool()
    assert tool.name == "maps_route"
    assert tool.args_schema is MapsRouteInput


@patch("trip_planner.tools.maps_route.compute_route")
def test_tool_result(compute_mock):
    compute_mock.return_value = MapsRouteResponse(
        status="ok", retrieved_at=datetime.now(timezone.utc),
        origin="A", destination="B", travel_mode="DRIVE",
        distance_meters=1000, duration_seconds=120,
    )
    result = json.loads(MapsRouteTool().run(origin="A", destination="B"))
    assert result["status"] == "ok"
    assert result["distance_meters"] == 1000
    assert result["attribution"] == "Google Maps"
    compute_mock.assert_called_once_with("A", "B", "DRIVE")


@patch("trip_planner.tools.maps_route.compute_route")
def test_tool_no_route(compute_mock):
    compute_mock.return_value = MapsRouteResponse(
        status="no_route", retrieved_at=datetime.now(timezone.utc),
        origin="A", destination="B", travel_mode="TRANSIT",
    )
    result = json.loads(MapsRouteTool().run(origin="A", destination="B", travel_mode="TRANSIT"))
    assert result["status"] == "no_route"
    assert result["distance_meters"] is None


@patch("trip_planner.tools.maps_route.compute_route")
def test_tool_failure(compute_mock):
    compute_mock.side_effect = MapsRouteError("Google Routes API returned HTTP 429.")
    result = json.loads(MapsRouteTool().run(origin="A", destination="B"))
    assert result["status"] == "error"
    assert "429" in result["error"]
