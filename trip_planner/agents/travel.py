from crewai import Agent
from crewai.agent.planning_config import PlanningConfig

from trip_planner.agents.base import BaseAgent
from trip_planner.config.agent_identity import AgentIdentity
from trip_planner.config.personas.travel import (
    TRAVEL_AGENT_IDENTITY,
)

from trip_planner.llm import LLMOverrides, create_llm

class TravelAgent(BaseAgent):
    """The existing travel persona, reusable by any travel task."""

    identity = TRAVEL_AGENT_IDENTITY

def create_travel_agent(
    overrides: LLMOverrides | None = None,
    verbose: bool = True,
    max_iter: int = 5,
    planning_config: PlanningConfig | None = None,
    identity: AgentIdentity | None = None,
) -> Agent:

    identity = (
        identity
        if identity is not None
        else TRAVEL_AGENT_IDENTITY
    )

    return Agent(
        role=identity.role,
        goal=identity.goal,
        backstory=identity.backstory,
        llm=create_llm(overrides=overrides),
        verbose=verbose,
        allow_delegation=False,
        max_iter=max_iter,
        planning_config=planning_config,
    )