from unittest.mock import patch

from trip_planner.agents.travel import (
    create_travel_agent,
)

from trip_planner.tasks.travel import (
    create_destination_research_task,
)

from trip_planner.crews.travel import (
    create_travel_crew,
)


@patch("trip_planner.agents.travel.Agent")
@patch("trip_planner.agents.travel.create_llm")
def test_travel_agent(mock_llm, mock_agent):

    result = create_travel_agent(
        verbose=False,
    )

    kwargs = mock_agent.call_args.kwargs

    assert kwargs["role"] == (
        "Travel Research and Logistics Specialist"
    )

    assert kwargs["llm"] is mock_llm.return_value
    assert kwargs["allow_delegation"] is False
    assert kwargs["verbose"] is False
    assert kwargs["max_iter"] == 5

    assert result is mock_agent.return_value


@patch("trip_planner.tasks.travel.Task")
def test_destination_task(mock_task):

    agent = object()

    create_destination_research_task(
        agent=agent,
    )

    kwargs = mock_task.call_args.kwargs

    assert kwargs["agent"] is agent

    assert (
        "{trip_request}"
        in kwargs["description"]
    )

    assert kwargs["expected_output"]


@patch("trip_planner.crews.travel.Crew")
@patch(
    "trip_planner.crews.travel."
    "create_destination_research_task"
)
@patch(
    "trip_planner.crews.travel."
    "create_travel_agent"
)
def test_travel_crew(
    mock_agent,
    mock_task,
    mock_crew,
):

    create_travel_crew(verbose=False)

    mock_task.assert_called_once_with(
        agent=mock_agent.return_value,
    )

    kwargs = mock_crew.call_args.kwargs

    assert kwargs["agents"] == [
        mock_agent.return_value
    ]

    assert kwargs["tasks"] == [
        mock_task.return_value
    ]

    assert kwargs["memory"] is False
    assert kwargs["cache"] is False
    assert kwargs["verbose"] is False

    assert kwargs["process"].value == "sequential"