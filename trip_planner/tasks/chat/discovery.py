"""Conversational discovery research task."""
from trip_planner.agents.travel import TravelAgent
from trip_planner.models.discovery import DiscoveryReport
from trip_planner.tasks.base import ResearchTask


class DestinationDiscoveryTask(ResearchTask):
    name = "chat_discovery"
    agent_class = TravelAgent
    output_model = DiscoveryReport
    search_calls = 2
    extract_calls = 0
    maps_calls = 0
    expected_output = 'Up to the supplied candidate_limit provisional candidates, concise limitations, optional follow-up.'
    description = """
Suggest up to candidate_limit plausible destinations for this request. Respect country
exclusions and user constraints. Search focused queries for connectivity when a
flight constraint or availability question matters. Return a brief rationale and
indicative maximum flight segment across both directions only when supported by
retrieved evidence; otherwise leave it null. Use duration_evidence_ids and
nonstop_evidence_ids separately for those claims. Never guess live fares or availability. If a dated comparison is requested and confirmed airport codes, dates and party size are available, flight_search may be used (if exposed). Route lookup can verify an important land journey, but do not use it for unrelated details. If the user requests comparison, focus on their named options.
Do NOT research hotels, road regulations, visa or full itineraries by default.
Candidates are possibilities unless mandatory constraints have supporting evidence.
Use suitability_rationale for each candidate. Keep experiences and feasibility_questions short. Leave findings empty and use candidates for the output.
"""