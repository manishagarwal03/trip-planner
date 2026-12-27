"""Compatibility entry point for the earlier conversational agent factory."""
from crewai import Agent

from trip_planner.agents.router import ConversationRouterAgent
from trip_planner.agents.visa import VisaAgent
from trip_planner.agents.planning import PlanningAgent
from trip_planner.llm import LLMOverrides
from trip_planner.models.conversation import Capability

# Preserve old names for code importing these identities directly.
ROUTER = ConversationRouterAgent.identity
VISA = VisaAgent.identity
PLANNER = PlanningAgent.identity

def create_conversation_agent(overrides: LLMOverrides, action: Capability | None,
                              verbose: bool = False, max_iter: int = 5) -> Agent:
    if action is None:
        return ConversationRouterAgent.build(overrides, verbose, max_iter)
    from trip_planner.tasks.conversation import get_task_definition

    return get_task_definition(action).build_agent(overrides, verbose, max_iter)
