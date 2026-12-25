from crewai import Crew, Process

from trip_planner.agents.travel import (
    create_travel_agent,
)

from trip_planner.tasks.travel import (
    create_destination_research_task,
)

from trip_planner.llm import LLMOverrides


def create_travel_crew(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
) -> Crew:

    agent = create_travel_agent(
        overrides=overrides,
        verbose=verbose,
    )

    task = create_destination_research_task(
        agent=agent,
    )

    return Crew(
        agents=[agent],
        tasks=[task],

        process=Process.sequential,
        verbose=verbose,
        memory=False,
        cache=False,
    )