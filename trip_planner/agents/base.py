"""Application-level agent definition, not a subclass of CrewAI's runtime Agent."""
from typing import ClassVar

from crewai import Agent

from trip_planner.config.agent_identity import AgentIdentity
from trip_planner.llm import LLMOverrides, create_llm


class BaseAgent:
    """Reusable identity and construction policy for a fresh runtime agent."""

    identity: ClassVar[AgentIdentity]

    @classmethod
    def build(cls, overrides: LLMOverrides | None = None,
              verbose: bool = False, max_iter: int = 5) -> Agent:
        identity = cls.identity
        return Agent(
            role=identity.role,
            goal=identity.goal,
            backstory=identity.backstory,
            llm=create_llm(overrides=overrides),
            verbose=verbose,
            allow_delegation=False,
            max_iter=max_iter,
            planning_config=None,
        )