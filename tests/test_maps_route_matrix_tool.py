"""CrewAI wrapper tests; mocked service only."""
import json
from unittest.mock import patch
from trip_planner.services.maps_route_matrix import MapsRouteMatrixError
from trip_planner.tools.maps_route_matrix import MapsRouteMatrixTool


def test_tool_calls_service():
    with patch("trip_planner.tools.maps_route_matrix.compute_route_matrix") as service:
        service.return_value.model_dump_json.return_value = '{"status":"ok"}'
        assert json.loads(MapsRouteMatrixTool()._run(["A", "B"]))["status"] == "ok"
        service.assert_called_once_with(["A", "B"], None, "DRIVE")


def test_tool_returns_sanitized_error():
    with patch("trip_planner.tools.maps_route_matrix.compute_route_matrix",
               side_effect=MapsRouteMatrixError("HTTP 429")):
        assert json.loads(MapsRouteMatrixTool()._run(["A"]))["status"] == "error"
