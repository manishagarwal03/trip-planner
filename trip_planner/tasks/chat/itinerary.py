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
Populate days only for a requested day-by-day plan, within the requested trip duration, in chronological order, one entry per day. Use findings for other activities or budget questions. Do not duplicate days in findings. Do not recommend hotels or repeat earlier hotel research unless specifically requested; use the base city to plan only. Use maps_experience_places and maps_experience_route when available to inform activity selection and journey timing. When the user explicitly asks to consider live flights, call flight_search if available and all required inputs are confirmed. Otherwise state that live fares/timings were not checked. For other itineraries use flight_search only when materially relevant. Use the confirmed start_date and return_date separately; never infer the return date from duration_days, substitute another date, or silently change round-trip to one-way. Consider the arrival and departure timing when allocating days. Do not claim matrix-optimized ordering; direct Google Maps route matrices are separately routed by the Concierge (or debug /matrix).
"""