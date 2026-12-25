from typing import Literal

from crewai import Crew, Process
from crewai.agent.planning_config import PlanningConfig
from crewai.utilities.constants import NOT_SPECIFIED

from trip_planner.agents.travel import create_travel_agent
from trip_planner.config.agent_identity import AgentIdentity
from trip_planner.llm import LLMOverrides
from trip_planner.tasks.destination_discovery import (
    create_destination_discovery_task,
)
from trip_planner.tasks.transportation_research import (
    create_transportation_research_task,
)


ContextMode = Literal[
    "implicit",
    "explicit",
    "disabled",
]

def create_travel_research_crew(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
    max_iter: int = 5,
    planning_config: PlanningConfig | None = None,
    identity: AgentIdentity | None = None,
    max_candidates: int = 10,
    context_mode: ContextMode = "explicit",
) -> Crew:

    if context_mode not in {
        "implicit",
        "explicit",
        "disabled",
    }:
        raise ValueError(
            f"Unsupported context mode: {context_mode}"
        )

    agent = create_travel_agent(
        overrides=overrides,
        verbose=verbose,
        max_iter=max_iter,
        planning_config=planning_config,
        identity=identity,
    )

    discovery_task = create_destination_discovery_task(
        agent=agent,
        max_candidates=max_candidates,
    )

    if context_mode == "explicit":
        transportation_context = [discovery_task]

    elif context_mode == "implicit":
        transportation_context = NOT_SPECIFIED

    else:
        transportation_context = None

    transportation_task = create_transportation_research_task(
        agent=agent,
        context=transportation_context,
    )

    return Crew(
        agents=[agent],
        tasks=[
            discovery_task,
            transportation_task,
        ],
        process=Process.sequential,
        verbose=verbose,
        memory=False,
        cache=False,
    )