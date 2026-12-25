import pytest

from crewai import Agent, LLM

from experiments.phase_1.task_variants import (
    STRICT_CONSTRAINT_INSTRUCTIONS,
    TASK_VARIANTS,
    create_baseline_task,
    create_strict_constraint_task,
)

from trip_planner.tasks.travel import (
    create_destination_research_task,
)


@pytest.fixture
def agent():

    return Agent(
        role="Test Travel Agent",
        goal="Evaluate travel destinations",
        backstory="Test travel specialist",
        llm=LLM(
            model="openai/gpt-4o-mini",
            api_key="test-api-key",
        ),
        verbose=False,
        allow_delegation=False,
    )


def test_baseline_task_matches_production_task(agent):
    production_task = (
        create_destination_research_task(agent)
    )

    baseline_task = create_baseline_task(agent)
    assert (
        baseline_task.description
        == production_task.description
    )

    assert (
        baseline_task.expected_output
        == production_task.expected_output
    )

    assert baseline_task.agent is agent


def test_strict_task_contains_constraint_instructions(
    agent,
):

    task = create_strict_constraint_task(agent)
    assert (
        STRICT_CONSTRAINT_INSTRUCTIONS
        in task.description
    )

    assert (
        "MANDATORY CONSTRAINT ENFORCEMENT:"
        in task.description
    )


def test_strict_task_preserves_expected_output(agent):
    baseline = create_baseline_task(agent)
    strict = create_strict_constraint_task(agent)

    assert (
        strict.expected_output
        == baseline.expected_output
    )


def test_strict_task_preserves_original_description(
    agent,
):

    baseline = create_baseline_task(agent)
    strict = create_strict_constraint_task(agent)

    reconstructed_baseline = (
        strict.description.replace(
            f"{STRICT_CONSTRAINT_INSTRUCTIONS}\n\n",
            "",
            1,
        )
    )

    assert (
        reconstructed_baseline
        == baseline.description
    )


def test_strict_instructions_inserted_before_scope(
    agent,
):

    task = create_strict_constraint_task(agent)
    strict_position = task.description.index(
        "MANDATORY CONSTRAINT ENFORCEMENT:"
    )

    scope_position = task.description.index(
        "SCOPE:"
    )

    assert strict_position < scope_position


def test_strict_task_does_not_modify_production_task(
    agent,
):

    original = create_baseline_task(agent)
    original_description = original.description
    create_strict_constraint_task(agent)
    new_baseline = create_baseline_task(agent)

    assert (
        original.description
        == original_description
    )

    assert (
        new_baseline.description
        == original_description
    )

    assert (
        STRICT_CONSTRAINT_INSTRUCTIONS
        not in new_baseline.description
    )


def test_task_variants_return_fresh_instances(agent):
    first = create_strict_constraint_task(agent)
    second = create_strict_constraint_task(agent)
    assert first is not second
    assert first.description == second.description


def test_trip_request_placeholder_preserved(agent):
    for factory in TASK_VARIANTS.values():
        task = factory(agent)
        assert "{trip_request}" in task.description


def test_task_variant_registry():
    assert set(TASK_VARIANTS) == {
        "baseline",
        "strict",
    }


def test_strict_task_preserves_agent(agent):
    task = create_strict_constraint_task(agent)
    assert task.agent is agent