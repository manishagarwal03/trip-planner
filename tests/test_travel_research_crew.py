from unittest.mock import patch

import pytest

from crewai import Agent, LLM, Process
from crewai.utilities.constants import NOT_SPECIFIED

from trip_planner.crews.travel_research import (
    create_travel_research_crew,
)


@pytest.fixture
def agent():

    return Agent(
        role="Test Travel Agent",
        goal="Research travel destinations",
        backstory="Experienced travel specialist",

        llm=LLM(
            model="openai/gpt-4o-mini",
            api_key="test-api-key",
        ),

        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )


@pytest.fixture
def crew_factory(agent):

    with patch(
        "trip_planner.crews.travel_research."
        "create_travel_agent",
        return_value=agent,
    ) as mock_factory:

        yield mock_factory


def test_crew_has_one_agent_and_two_tasks(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False
    )

    assert len(crew.agents) == 1
    assert len(crew.tasks) == 2

    crew_factory.assert_called_once()


def test_tasks_share_same_agent(crew_factory):
    crew = create_travel_research_crew(
        verbose=False
    )

    assert crew.tasks[0].agent is crew.agents[0]
    assert crew.tasks[1].agent is crew.agents[0]


def test_tasks_share_same_llm(crew_factory):
    crew = create_travel_research_crew(
        verbose=False
    )

    assert (
        crew.tasks[0].agent.llm
        is crew.tasks[1].agent.llm
    )


def test_explicit_context(crew_factory):
    crew = create_travel_research_crew(
        verbose=False,
        context_mode="explicit",
    )

    discovery_task = crew.tasks[0]
    transportation_task = crew.tasks[1]

    assert transportation_task.context is not None

    assert len(transportation_task.context) == 1

    assert (
        transportation_task.context[0]
        is discovery_task
    )

def test_implicit_context(crew_factory):

    crew = create_travel_research_crew(
        verbose=False,
        context_mode="implicit",
    )

    assert crew.tasks[1].context is NOT_SPECIFIED


def test_disabled_context(crew_factory):

    crew = create_travel_research_crew(
        verbose=False,
        context_mode="disabled",
    )

    assert crew.tasks[1].context is None

def test_default_context_is_explicit(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False
    )

    assert crew.tasks[1].context == [
        crew.tasks[0]
    ]


def test_sequential_execution(crew_factory):
    crew = create_travel_research_crew(
        verbose=False
    )

    assert crew.process == Process.sequential


def test_both_tasks_receive_trip_request(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False
    )

    for task in crew.tasks:

        assert "{trip_request}" in task.description


def test_candidate_limit_is_configurable(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False,
        max_candidates=5,
    )

    assert (
        "up to 5 unique"
        in crew.tasks[0].description
    )


def test_memory_and_cache_disabled(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False
    )

    assert crew.memory is False
    assert crew.cache is False


def test_transportation_does_not_generate_candidates(
    crew_factory,
):

    crew = create_travel_research_crew(
        verbose=False
    )

    assert (
        "Do not independently generate additional"
        in crew.tasks[1].description
    )


def test_invalid_context_mode(crew_factory):
    with pytest.raises(
        ValueError,
        match="Unsupported context mode",
    ):

        create_travel_research_crew(
            verbose=False,
            context_mode="invalid",
        )