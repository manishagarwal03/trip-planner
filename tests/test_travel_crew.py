from unittest.mock import Mock

from crewai import Task

from trip_planner.crews.travel import create_travel_crew

from experiments.phase_1.task_variants import (
    create_strict_constraint_task,
    STRICT_CONSTRAINT_INSTRUCTIONS,
)


def test_travel_crew_accepts_custom_task_factory():
    def custom_task_factory(agent):

        return Task(
            description=(
                "Evaluate the following trip: "
                "{trip_request}"
            ),
            expected_output="A test travel report.",
            agent=agent,
        )

    factory = Mock(
        side_effect=custom_task_factory
    )

    crew = create_travel_crew(
        verbose=False,
        task_factory=factory,
    )

    factory.assert_called_once_with(
        crew.agents[0]
    )

    assert len(crew.tasks) == 1
    assert (
        crew.tasks[0].expected_output
        == "A test travel report."
    )

    assert (
        crew.tasks[0].agent
        is crew.agents[0]
    )


def test_travel_crew_default_task_unchanged():
    crew = create_travel_crew(
        verbose=False,
    )

    task = crew.tasks[0]
    assert (
        "{trip_request}"
        in task.description
    )

    assert (
        STRICT_CONSTRAINT_INSTRUCTIONS
        not in task.description
    )


def test_travel_crew_strict_task_variant():
    crew = create_travel_crew(
        verbose=False,
        task_factory=create_strict_constraint_task,
    )

    assert len(crew.agents) == 1
    assert len(crew.tasks) == 1

    assert (
        STRICT_CONSTRAINT_INSTRUCTIONS
        in crew.tasks[0].description
    )

    assert (
        crew.agents[0].planning_config
        is None
    )

    assert crew.memory is False
    assert crew.cache is False