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
    maps_calls = 1
    expected_output = 'A concise TransportationReport with only relevant structured fields populated, up to ten generic findings if needed, evidence IDs, limitations and optional follow-up.'
    description = """
Answer only the requested transportation question, e.g. flights, getting around,
self-drive or transfers. Search operator or official sources for current factual
claims. For a requested point-to-point land route, call maps_route with precise city/country endpoints and appropriate mode before quoting distance or duration. Cite its evidence_id in the regional_journey; never use maps for flights. Search for road conditions and restrictions when material. If Maps fails, leave numeric route estimates null.
Maps estimates are attributed to Google Maps; routing alone does not establish
road access, legal permission or safety. No live booking inventory is connected.
Distinguish rough estimates from live availability; if road or legal access
matters, use authoritative sources or explicitly state uncertainty.
Use primary_options for relevant longer-distance routes, local_mobility_options for local modes, regional_journeys for relevant point-to-point trips, and restrictions for sourced restrictions. Do not duplicate these in findings. Use generic findings for other questions. Keep each option list to at most three; leave irrelevant lists empty. Only give price, longest flight segment and nonstop claims with their specific evidence IDs.
"""