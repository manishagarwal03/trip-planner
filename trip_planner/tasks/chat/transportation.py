"""Conversational transportation research task."""
from trip_planner.agents.travel import TravelAgent
from trip_planner.models.transportation import TransportationReport
from trip_planner.tasks.base import ResearchTask


class TransportationTask(ResearchTask):
    name = "chat_transport"
    agent_class = TravelAgent
    output_model = TransportationReport
    search_calls = 2
    extract_calls = 1
    maps_calls = 0
    expected_output = 'A concise TransportationReport with only relevant structured fields populated, up to ten generic findings if needed, evidence IDs, limitations and optional follow-up.'
    description = """
Answer only the requested transportation question, e.g. flights, getting around,
self-drive or transfers. Search operator or official sources for current factual
claims. For an explicitly requested driving-time or distance comparison, call maps_experience_route when available; a web snippet is not a substitute for route distance/duration. Leave numbers null without matching Maps evidence. Search for road conditions and restrictions when material.
For a requested date-specific fare snapshot, use flight_search if available and all parameters confirmed. If not available, do not claim live fares. The UI displays verified returned flight options separately. Road routing alone does not establish legal access or safety.
Distinguish rough estimates from live availability; if road or legal access
matters, use authoritative sources or explicitly state uncertainty.
Use primary_options for relevant longer-distance routes, local_mobility_options for local modes, regional_journeys for relevant point-to-point trips, and restrictions for sourced restrictions. Do not duplicate these in findings. Use generic findings for other questions. Keep each option list to at most three; leave irrelevant lists empty. Only give price, longest flight segment and nonstop claims with their specific evidence IDs.
"""