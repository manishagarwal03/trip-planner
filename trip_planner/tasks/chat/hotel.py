"""Conversational hotel research task."""
from trip_planner.agents.planning import PlanningAgent
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.tasks.base import ResearchTask


class HotelResearchTask(ResearchTask):
    name = "chat_hotel"
    agent_class = PlanningAgent
    output_model = HotelResearchReport
    search_calls = 2
    extract_calls = 0
    maps_calls = 0
    expected_output = 'A concise HotelResearchReport with only relevant structured fields populated, up to ten generic findings if needed, evidence IDs, limitations and optional follow-up.'
    description = """
When research_scope=hotel_activities, retained_hotel_names contains exactly one
property. Research that exact property's on-site recreational activities for
the confirmed party, using focused web searches (prefer the official resort
site). Never substitute a nearby resort or destination attraction. Return only
that one matching property in hotels, activity-specific amenities and relevant
age, access, fee, seasonal and inclusion restrictions; leave price and unrelated
facilities empty. Every activity requires related retrieved evidence; do not
assume a pool, safari, nature walk, kids club or other activity from the resort
category. Distinguish organized off-site experiences from on-site activities;
do not describe nearby attractions as resort facilities. If no relevant
evidence is returned, return no activities or no hotel; disclose the gap.
Do not return recommended_areas or general findings for this scope.
For other requests:
When research_scope=hotel_compare, the supplied retained_hotel_names are the
entire comparison set. Use previous_findings before searching. Search only the
missing price/amenity facts for those exact properties, never look for alternatives.
Return the decision first in findings: one provisional preference-based choice
and why, or explicitly say why a ranking cannot be established. Do not assert
best value without comparable price basis and inclusions; distinguish best fit
from best value. No new properties or recommended areas. For this mode, return the same named properties in hotels with typed
estimated_nightly_price, price_basis and price_evidence_ids when supported.
Missing price is null. Do not claim the total trip budget fits on the basis of
a nightly rate; the application computes only unit-specific estimates.
Preserve the exact advertised price unit in price_basis (per room, per person,
per adult, per child, or unclear). Never relabel a per-person price as a room
rate, infer a child tariff, or subtract a single traveller rate from the family
budget. Do not calculate a family total without explicit applicable rates. Findings may explain non-price differences,
but must not invent totals or a confirmed ranking.
Answer the accommodation question only, focusing on the city specified in the latest message or base_city. For named properties, use focused web searches before asserting amenities. Suggest a few suitable areas or named
properties when relevant, supported by retrieved sources. Match family size,
preferences and budget when known. The total budget is for the entire party
and entire trip, NOT a hotel budget. Before the first search, plan a realistic
accommodation target for all nights after allowing for transport, meals,
activities and contingency. Use a supplied illustrative accommodation
allowance in previous_findings if present; otherwise make a provisional
search target based on the actual trip, not a fixed percentage. Search for
family-room rates in that target, including simpler lodges/homestays or nearby
bases if compatible with the user's location. Use the second search to seek
lower-priced options when the first search yields only expensive ones.
Do not fill a requested count with luxury properties that appear to exhaust
the entire budget. Return fewer options if necessary; if none can be supported,
explain that affordability is unestablished. Do not replace a specifically
requested property or retained comparison set; answer its question and explain
the price conflict. Keep rationale focused on non-price fit; no affordability
judgments or trip totals in rationale, findings or limitations. A per-person
price, unclear unit or unverified occupancy cannot establish family cost. Never assert the entire trip fits from an accommodation rate alone; note non-room trip costs remain unknown. No booking inventory or real-time hotel
pricing provider is connected; never claim availability or exact current fares.
If exact dates matter, ask or provide provisional options.
For named hotels populate hotels (at most three); use recommended_areas for area suggestions, findings for general questions. Do not repeat the same facts in findings. Unknown amenities remain null. Price requires a retrieved source and a clear price_basis; leave price null otherwise. Never imply live availability. Use maps_experience_places when available and useful for public hotel discovery, and maps_experience_route for a meaningful transfer comparison. Verify amenities using focused sources when material.
Keep each hotel concise: one reason it fits, only relevant amenities, and material limitations. Avoid repeating parking or breakfast in both rationale and dedicated fields. If the user asks a narrow amenity question, address that first.
Keep internal evidence IDs only in the structured evidence fields, never in narrative text.
"""