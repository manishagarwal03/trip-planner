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
Search focused public sources before suggesting up to candidate_limit plausible destinations.
Use separate focused queries for the most relevant geography and transport constraints;
cite candidate-specific evidence, not a generic source for all options. Read the
latest message, confirmed context and notes together. Explicit constraints in
the message are mandatory even if a typed field was omitted. Respect domestic-
only and road travel scope; do not substitute air travel. Do not claim specific
driving durations without relevant route evidence. For road-based discovery
use estimated_drive_hours and drive_evidence_ids only if a retrieved source explicitly
supports the origin-to-candidate road journey. Leave unknown durations null. Apply
travel_scope using origin_country; do not treat a driving limit as a flight limit.
When origin_country is absent and geographic scope matters, use existing
search budget to retrieve a source explicitly qualifying the origin city and
country (e.g., a route guide identifying the origin city, state, country).
Use the first combined origin-geography/route query to seek that explicit
qualification, not merely the destination country; use the remaining query
for missing candidate-specific journey evidence. Standard alternate spellings
of the same origin may appear in retrieved sources.
Never guess the user's origin country from the candidate list.
If compare_previous_candidates=true,
compare ONLY prior_candidates (exact city/region and country names), and use
rank the best provisional fit first, based on the latest comparison criteria.
Use comparison_rationale to give the specific experiential trade-off versus the other
choices, separate from transport information. Do not treat uncertain connectivity as verified. If the latest message asks
to compare the existing shortlist, use prior_candidates even if the flag is
missing. Otherwise prior_candidates are reference only; new discovery is allowed.
Respect country exclusions and user constraints. Search focused queries for connectivity when a
flight constraint or availability question matters. Return a brief rationale and
indicative maximum flight duration across BOTH directions only when retrieved
evidence directly supports the stated origin, candidate and both directions. Do
not use distance estimates, generic route articles, one-way durations or unrelated
airports as proof of compliance. If evidence is incomplete, leave fields null. Use duration_evidence_ids and
nonstop_evidence_ids separately for those claims. Never guess live fares or availability. If a dated comparison is requested and confirmed airport codes, dates and party size are available, flight_search may be used (if exposed). Route lookup can verify an important land journey, but do not use it for unrelated details. If the user requests comparison, focus on their named options.
Do NOT research hotels, road regulations, visa or full itineraries by default.
Explicitly exclude any known violation. Do not fill the quota with an unsuitable
option. Separate plausible but unverified options from researched options. Never
state that a hard constraint is met simply because a source exists.
Use suitability_rationale for experiential fit only; place journey facts in the dedicated fields. Keep experiences and feasibility_questions short. Leave findings empty and use candidates for the output.
Keep each experiential rationale to one short sentence, with two or three highlights. Use short verification notes rather than a long checklist. If candidate_limit is one, return only the strongest suitable provisional option.
Keep internal evidence IDs only in the structured evidence fields, never in narrative text.
"""