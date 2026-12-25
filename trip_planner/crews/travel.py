from collections.abc import Callable

from crewai import Agent, Crew, Process, Task
from crewai.agent.planning_config import PlanningConfig

from trip_planner.agents.travel import create_travel_agent
from trip_planner.config.agent_identity import AgentIdentity
from trip_planner.llm import LLMOverrides
from trip_planner.tasks.travel import (
    create_destination_research_task,
)

TravelTaskFactory = Callable[[Agent], Task]


def create_travel_crew(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
    max_iter: int = 5,
    planning_config: PlanningConfig | None = None,
    identity: AgentIdentity | None = None,
    task_factory: TravelTaskFactory | None = None,
) -> Crew:

    agent = create_travel_agent(
        overrides=overrides,
        verbose=verbose,
        max_iter=max_iter,
        planning_config=planning_config,
        identity=identity,
    )

    factory = (
        task_factory
        if task_factory is not None
        else create_destination_research_task
    )

    task = factory(agent)

    return Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=verbose,
        memory=False,
        cache=False,
    )