"""Conversational itinerary research task."""
from trip_planner.agents.planning import PlanningAgent
from trip_planner.models.plan import ItineraryReport
from trip_planner.tasks.base import ResearchTask


class ItineraryTask(ResearchTask):
    name = "chat_itinerary"
    agent_class = PlanningAgent
    output_model = ItineraryReport
    search_calls = 1
    extract_calls = 0
    maps_calls = 0
    expected_output = 'A concise ItineraryReport with only relevant structured fields populated, up to ten generic findings if needed, evidence IDs, limitations and optional follow-up.'
    description = """
Answer the requested activities, itinerary or trip-budget question, using supplied
previous findings when relevant. Do not rerun every specialist. Include explicitly requested places_of_interest and itinerary_pace when feasible; explain omissions. Prioritize the researched base city and regional journeys. For day-by-day
plans, use the requested duration and reasonable pace. For budget questions,
make rough allocations with clear assumptions, don't invent live prices or claim
budget compliance. Respect known eligibility constraints and avoid portraying
unverified transport or visa assumptions as confirmed. Search only material
missing facts. Use previous evidence IDs only when they support the same claim.
Populate days only for a requested day-by-day plan, within the requested trip duration, in chronological order, one entry per day. Use findings for other activities or budget questions. Do not duplicate days in findings.
"""
