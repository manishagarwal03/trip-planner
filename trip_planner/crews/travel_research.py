from typing import Literal
from crewai import Agent, Crew, Process, Task
from crewai.agent.planning_config import PlanningConfig
from crewai.utilities.constants import NOT_SPECIFIED

from trip_planner.agents.travel import (
    create_travel_agent,
)

from trip_planner.config.agent_identity import (
    AgentIdentity,
)

from trip_planner.llm import LLMOverrides
from trip_planner.services.research import ResearchSession
from trip_planner.tools.research import research_tools, research_instructions
from trip_planner.tasks.destination_discovery import (
    create_destination_discovery_task,
)

from trip_planner.tasks.transportation_research import (
    create_transportation_research_task,
)

from trip_planner.tasks.primary_transportation import (
    create_primary_transportation_task,
)

from trip_planner.tasks.local_transportation import (
    create_local_transportation_task,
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

    """
    Legacy two-task Crew retained for Phase 1 experiments.
    Not used by the production TravelResearchFlow.
    """

    if context_mode not in (
        "implicit",
        "explicit",
        "disabled",
    ):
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
        transportation_context = [
            discovery_task,
        ]

    elif context_mode == "implicit":
        transportation_context = NOT_SPECIFIED

    else:
        transportation_context = None

    transportation_task = (
        create_transportation_research_task(
            agent=agent,
            context=transportation_context,
        )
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

def create_travel_task_crew(
    agent: Agent,
    task: Task,
    verbose: bool = False,
    session: ResearchSession | None = None,
) -> Crew:
    """Create a single-task execution unit using an existing agent."""
    # CrewAI 1.15.54 can retain the previous Crew on its executor.
    # Rebuild the execution runtime at the next kickoff, but keep the
    # same specialist Agent and LLM.
    agent.agent_executor = None
    if session is not None:
        task.tools = research_tools(session)
        task.description += research_instructions(session)
    return Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        planning=False,
        **({"tracing": False} if session is not None else {}),
        verbose=verbose,
        memory=False,
        cache=False,
    )


def create_destination_discovery_crew(
    agent: Agent,
    max_candidates: int = 10,
    verbose: bool = False,
    session: ResearchSession | None = None,
) -> Crew:
    task = create_destination_discovery_task(
        agent=agent,
        max_candidates=max_candidates,
        structured_output=True,
        typed_input=True,
    )
    return create_travel_task_crew(agent, task, verbose, session)


def create_primary_transportation_crew(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
    max_iter: int = 5,
    max_options_per_destination: int = 2,
    *,
    agent: Agent | None = None,
    session: ResearchSession | None = None,
) -> Crew:
    # Keep standalone construction available. The Flow supplies its shared agent.
    # Kickoff uses the PrimaryTransportationInput contract.
    if agent is None:
        agent = create_travel_agent(
            overrides=overrides,
            verbose=verbose,
            max_iter=max_iter,
            planning_config=None,
        )

    task = create_primary_transportation_task(
        agent=agent,
        max_options_per_destination=max_options_per_destination,
    )
    return create_travel_task_crew(agent, task, verbose, session)


def create_local_transportation_crew(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
    max_iter: int = 5,
    *,
    agent: Agent | None = None,
    session: ResearchSession | None = None,
) -> Crew:
    if agent is None:
        agent = create_travel_agent(
            overrides=overrides,
            verbose=verbose,
            max_iter=max_iter,
            planning_config=None,
        )

    task = create_local_transportation_task(agent=agent)
    return create_travel_task_crew(agent, task, verbose, session)