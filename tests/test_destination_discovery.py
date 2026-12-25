
from functools import partial

import pytest

from crewai import Agent, LLM, Task

from trip_planner.models.discovery import (
    DestinationDiscoveryResult,
)

from trip_planner.tasks.destination_discovery import (
    create_destination_discovery_task,
)


@pytest.fixture
def agent() -> Agent:

    return Agent(
        role="Travel Research Specialist",
        goal="Discover suitable travel destinations",
        backstory="Experienced travel research specialist",
        llm=LLM(
            model="openai/gpt-4o-mini",
            api_key="test-api-key",
        ),
        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )


def normalize_prompt(value: str) -> str:

    return " ".join(value.split()).lower()


def test_task_type(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    assert isinstance(task, Task)


def test_task_agent_assignment(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    assert task.agent is agent


def test_task_name(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    assert task.name == "destination_discovery"


def test_default_candidate_count(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    description = normalize_prompt(
        task.description
    )

    expected_output = normalize_prompt(
        task.expected_output
    )

    assert "generate up to 10 unique" in description

    assert (
        "up to 10 provisional candidates"
        in expected_output
    )


@pytest.mark.parametrize(
    "max_candidates",
    [1, 3, 5, 10, 20],
)
def test_custom_candidate_count(
    agent,
    max_candidates,
):

    task = create_destination_discovery_task(
        agent=agent,
        max_candidates=max_candidates,
    )

    description = normalize_prompt(
        task.description
    )

    expected_output = normalize_prompt(
        task.expected_output
    )

    assert (
        f"generate up to {max_candidates} unique"
        in description
    )

    assert (
        f"up to {max_candidates} provisional candidates"
        in expected_output
    )


@pytest.mark.parametrize(
    "max_candidates",
    [0, -1, -10],
)
def test_invalid_candidate_count(
    agent,
    max_candidates,
):

    with pytest.raises(
        ValueError,
        match="max_candidates must be greater than zero",
    ):

        create_destination_discovery_task(
            agent=agent,
            max_candidates=max_candidates,
        )


def test_trip_request_placeholder(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    assert "{trip_request}" in task.description


def test_discovery_task_scope(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    description = normalize_prompt(
        task.description
    )

    assert (
        "focus exclusively on destination discovery"
        in description
    )

    assert (
        "do not perform detailed transportation research"
        in description
    )

    assert (
        "do not recommend hotels"
        in description
    )

    assert (
        "do not create itineraries"
        in description
    )

    assert (
        "do not perform detailed budget analysis"
        in description
    )

    assert (
        "do not select a final destination"
        in description
    )


def test_excluded_countries_instruction(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    description = normalize_prompt(
        task.description
    )

    assert (
        "do not include destinations from explicitly excluded countries"
        in description
    )


def test_provisional_candidate_instruction(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    description = normalize_prompt(
        task.description
    )

    assert (
        "every candidate is provisional"
        in description
    )

    assert (
        "do not claim confirmed flight duration"
        in description
    )


def test_empty_candidate_list_allowed(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    description = normalize_prompt(
        task.description
    )

    assert (
        "return an empty candidate list"
        in description
    )


def test_fresh_task_instances(agent):

    first_task = create_destination_discovery_task(
        agent=agent,
    )

    second_task = create_destination_discovery_task(
        agent=agent,
    )

    assert first_task is not second_task

    assert first_task.id != second_task.id

    assert (
        first_task.description
        == second_task.description
    )

    assert (
        first_task.expected_output
        == second_task.expected_output
    )


def test_candidate_counts_are_independent(agent):

    first_task = create_destination_discovery_task(
        agent=agent,
        max_candidates=3,
    )

    second_task = create_destination_discovery_task(
        agent=agent,
        max_candidates=10,
    )

    first_description = normalize_prompt(
        first_task.description
    )

    second_description = normalize_prompt(
        second_task.description
    )

    assert (
        "generate up to 3 unique"
        in first_description
    )

    assert (
        "generate up to 10 unique"
        in second_description
    )

    assert (
        "generate up to 10 unique"
        not in first_description
    )

    assert (
        "generate up to 3 unique"
        not in second_description
    )


def test_partial_task_factory(agent):

    task_factory = partial(
        create_destination_discovery_task,
        max_candidates=5,
    )

    task = task_factory(agent)

    assert isinstance(task, Task)

    assert task.agent is agent

    assert (
        "generate up to 5 unique"
        in normalize_prompt(task.description)
    )


def test_structured_output_enabled(agent):

    task = create_destination_discovery_task(
        agent=agent,
        structured_output=True,
    )

    assert (
        task.output_pydantic
        is DestinationDiscoveryResult
    )


def test_structured_output_disabled(agent):

    task = create_destination_discovery_task(
        agent=agent,
        structured_output=False,
    )

    assert task.output_pydantic is None


def test_default_output_remains_raw(agent):

    task = create_destination_discovery_task(
        agent=agent,
    )

    assert task.output_pydantic is None


def test_structured_partial_task_factory(agent):

    task_factory = partial(
        create_destination_discovery_task,
        max_candidates=5,
        structured_output=True,
    )

    task = task_factory(agent)

    assert isinstance(task, Task)

    assert task.agent is agent

    assert (
        task.output_pydantic
        is DestinationDiscoveryResult
    )

    assert (
        "generate up to 5 unique"
        in normalize_prompt(task.description)
    )


def test_output_configuration_is_independent(agent):

    raw_task = create_destination_discovery_task(
        agent=agent,
        structured_output=False,
    )

    structured_task = create_destination_discovery_task(
        agent=agent,
        structured_output=True,
    )

    assert raw_task.output_pydantic is None

    assert (
        structured_task.output_pydantic
        is DestinationDiscoveryResult
    )

    assert raw_task is not structured_task