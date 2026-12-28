"""CrewAI adapter checks with no live calls."""
from datetime import date, timedelta
import json
from unittest.mock import patch
from trip_planner.services.flight_search import FlightSearchError
from trip_planner.tools.flight_search import FlightSearchTool


def test_tool_validates_and_forwards():
    day = date.today() + timedelta(days=30)
    with patch("trip_planner.tools.flight_search.search_flights") as service:
        service.return_value.model_dump_json.return_value = '{"status":"ok"}'
        result = FlightSearchTool()._run("DXB", "TBS", day, adults=2, nonstop_only=True)
        assert json.loads(result)["status"] == "ok"
        request = service.call_args.args[0]
        assert request.adults == 2 and request.nonstop_only
        assert request.departure_date == day


def test_tool_sanitizes_failures():
    with patch("trip_planner.tools.flight_search.search_flights", side_effect=FlightSearchError("HTTP 429")) as service:
        assert json.loads(FlightSearchTool()._run("DXB", "TBS", date.today()+timedelta(days=30)))["status"] == "error"
        service.reset_mock()
        assert json.loads(FlightSearchTool()._run("Dubai", "TBS", date.today()))["status"] == "error"
        service.assert_not_called()
