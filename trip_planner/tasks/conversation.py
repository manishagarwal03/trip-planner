"""Capability registry. The Flow does not need to know individual agent classes."""
from crewai import Agent, Task

from trip_planner.models.conversation import Capability
from trip_planner.models.research import ResearchBudget
from trip_planner.services.research import ResearchSession
from trip_planner.tasks.base import ResearchTask
from trip_planner.tasks.chat.router import UnderstandTurnTask
from trip_planner.tasks.chat.discovery import DestinationDiscoveryTask
from trip_planner.tasks.chat.transportation import TransportationTask
from trip_planner.tasks.chat.hotel import HotelResearchTask
from trip_planner.tasks.chat.visa import VisaResearchTask
from trip_planner.tasks.chat.itinerary import ItineraryTask

TASK_REGISTRY: dict[Capability, type[ResearchTask]] = {
    Capability.DISCOVERY: DestinationDiscoveryTask,
    Capability.TRANSPORT: TransportationTask,
    Capability.HOTEL: HotelResearchTask,
    Capability.VISA: VisaResearchTask,
    Capability.ITINERARY: ItineraryTask,
}

def get_task_definition(action: Capability) -> type[ResearchTask]:
    try:
        return TASK_REGISTRY[action]
    except KeyError as exc:
        raise ValueError(f"No specialist task registered for {action}") from exc

# These entry points preserve the earlier conversational implementation's API.
def budget_for(action: Capability) -> ResearchBudget:
    return get_task_definition(action).budget()

def create_router_task(agent: Agent) -> Task:
    return UnderstandTurnTask.build(agent)

def create_specialist_task(agent: Agent, action: Capability, session: ResearchSession) -> Task:
    return get_task_definition(action).build(agent, session)
