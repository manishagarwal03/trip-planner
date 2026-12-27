"""Agent and task class contracts; no live provider requests."""
from unittest.mock import patch

import pytest
from crewai import LLM

from trip_planner.agents.base import BaseAgent
from trip_planner.agents.router import ConversationRouterAgent
from trip_planner.agents.planning import PlanningAgent
from trip_planner.agents.travel import TravelAgent
from trip_planner.agents.visa import VisaAgent
from trip_planner.models.transportation import TransportationReport
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.models.visa import VisaResearchReport
from trip_planner.models.plan import ItineraryReport
from trip_planner.models.conversation import (
    Capability, DiscoveryReport, SpecialistReport, RouterDecision,
)
from trip_planner.services.research import ResearchSession
from trip_planner.tasks.base import BaseTask, ResearchTask
from trip_planner.tasks.chat.router import UnderstandTurnTask
from trip_planner.tasks.chat.discovery import DestinationDiscoveryTask
from trip_planner.tasks.chat.transportation import TransportationTask
from trip_planner.tasks.chat.hotel import HotelResearchTask
from trip_planner.tasks.chat.visa import VisaResearchTask
from trip_planner.tasks.chat.itinerary import ItineraryTask
from trip_planner.tasks.conversation import get_task_definition


EXPECTED = [
    (Capability.DISCOVERY, DestinationDiscoveryTask, TravelAgent, DiscoveryReport, (2, 0, 0)),
    (Capability.TRANSPORT, TransportationTask, TravelAgent, TransportationReport, (2, 1, 1)),
    (Capability.HOTEL, HotelResearchTask, PlanningAgent, HotelResearchReport, (2, 0, 0)),
    (Capability.VISA, VisaResearchTask, VisaAgent, VisaResearchReport, (2, 1, 0)),
    (Capability.ITINERARY, ItineraryTask, PlanningAgent, ItineraryReport, (1, 0, 0)),
]


@pytest.mark.parametrize("action,definition,agent_class,output,budget", EXPECTED)
def test_registry_and_budgets(action, definition, agent_class, output, budget):
    assert get_task_definition(action) is definition
    assert issubclass(definition, ResearchTask)
    assert issubclass(agent_class, BaseAgent)
    assert definition.agent_class is agent_class
    assert definition.output_model is output
    first, second = definition.budget(), definition.budget()
    assert first is not second
    assert (first.search_calls, first.extract_calls, first.maps_calls) == budget


@pytest.mark.parametrize("action,definition,agent_class,output,budget", EXPECTED)
def test_builds_fresh_crewai_objects(action, definition, agent_class, output, budget):
    llm = LLM(model="openai/gpt-4o-mini", api_key="test-api-key")
    with patch("trip_planner.agents.base.create_llm", return_value=llm):
        agent1 = definition.build_agent()
        agent2 = definition.build_agent()
    assert agent1 is not agent2
    assert agent1.role == agent_class.identity.role
    session = ResearchSession(definition.name, "test", definition.budget())
    task = definition.build(agent1, session)
    expected_names = {
        name for name, count in zip(("web_search", "web_extract", "maps_route"), budget)
        if count > 0
    }
    assert {tool.name for tool in task.tools} == expected_names
    assert task.agent is agent1
    assert task.output_pydantic is output
    assert "{task_input}" in task.description
    with pytest.raises(ValueError, match="research session"):
        definition.build(agent2)


def test_router_without_tools():
    assert issubclass(UnderstandTurnTask, BaseTask)
    assert UnderstandTurnTask.agent_class is ConversationRouterAgent
    assert UnderstandTurnTask.output_model is RouterDecision
    llm = LLM(model="openai/gpt-4o-mini", api_key="test-api-key")
    with patch("trip_planner.agents.base.create_llm", return_value=llm):
        agent = UnderstandTurnTask.build_agent(max_iter=2)
    task = UnderstandTurnTask.build(agent)
    assert task.output_pydantic is RouterDecision
    assert not task.tools


def test_complete_is_not_a_specialist_task():
    with pytest.raises(ValueError, match="No specialist task"):
        get_task_definition(Capability.COMPLETE)
