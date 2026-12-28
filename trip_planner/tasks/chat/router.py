"""Single Concierge task: intent, grounded delta and execution proposal."""
from trip_planner.agents.router import ConversationRouterAgent
from trip_planner.models.conversation import ConversationProposal, ContextField
from trip_planner.tasks.base import BaseTask


class UnderstandTurnTask(BaseTask):
    name = "understand_turn"
    agent_class = ConversationRouterAgent
    output_model = ConversationProposal
    expected_output = "One execution proposal and only grounded new or modified durable trip facts."
    description = """
CONFIRMED CONTEXT (reference, not new evidence):
{confirmed_context}
REFERENCE (history, pending work, tools, retry_hint):
{routing_context}
LATEST USER MESSAGE (only evidence for new facts and intent):
{latest_message}

Choose one execution_type:
- direct_reply: social, conceptual, setup/preference acknowledgement; no actions.
- clarification: intent genuinely unclear; one follow_up_question, no actions.
- specialist: recommendations, comparisons, practicality/safety, visa, itinerary or full trip; actions required. Flow handles missing prerequisites.
- tool: one simple factual lookup, no judgement, listed in available_live_tools; one matching action, tool_name, tool_arguments as JSON object string, response_mode=direct_render.
Actions (unique): discovery, transport, hotel, visa, itinerary, complete (explicit whole trip). Latest request wins. A requested itinerary with supporting flights/transfers/places is itinerary only; add transport only for a separate transport report.
Examples: "compare hotels with parking" -> specialist/hotel; "how long is the drive" -> tool/route; "would a day trip be practical, compare road restrictions" -> specialist/transport, no material change or saved excursion; "create itinerary with live flights" -> specialist/itinerary.
For non-tool modes leave tool_name, tool_arguments, response_mode empty. Specialist/tool need no reply or question. Direct reply gives a useful answer or tentative acknowledgement, not unvalidated facts.
Use candidate_limit=1-5 only as requested, default 3. Obey retry_hint.

Return DELTA only: updates=[] if no new durable facts. Each row: field, values (strings), quote (nonempty exact contiguous phrase from latest message, <=500 chars), clear (true only for explicit removal). Allowed fields:
""" + ", ".join(f.value for f in ContextField) + """.
No inferred or repeated facts, placeholders, prior-state quotes or paraphrased evidence. Preserve free-text wording, including singular/plural residence types. Normalize numbers, dates, currency, booleans only as needed.
- Record explicit origin/destination, dates, duration, party/ages, budget, constraints, passport/residence and durable preferences. Never infer country, nationality, residence or ages.
- Hotel parking/breakfast -> accommodation_preferences; global diet only if stated. Keep family, mobility, activities and pace preferences. Temporary query parameters, local endpoints and speculative outings are not durable trip changes. For a requested itinerary record new base_city, itinerary_pace and named places_of_interest (including proposed excursions).
- Destination selection: quote candidate name/ordinal. For explicit city and country, one destination value "City, Country" with complete quote; destination_country alone for country-only correction/completion. Airport codes never replace trip cities.
- Exact dates separately in start_date/return_date (ISO; quote each dated role); travel_window only flexible timing. "relaxed five-day itinerary" -> pace relaxed and duration 5 if new.
- Hard limits separately: "nonstop only" -> direct_flights_only=true; "maximum 240 minutes per direction" -> max_flight_hours=4; quote full count/unit phrase. Budget values amount and ISO currency; never assume party size or soften mandatory limits.

material_context_change=true for actual new/changed trip scope, dates, party, duration, budget, hard constraints, entry details, explicit trip setup or matching pending answer; even if a required value is missing. False for ordinary lookup, repeated facts, soft preferences and local day-trip advice. Still include grounded durable deltas. replace_trip_location=true only for explicit trip origin/destination/country replacement. resume_pending=true only when latest message answers recorded pending question for the chosen action; otherwise false (including absent/unrelated pending).
For research or updates, intent_quote must be exact contiguous latest-message text.

Direct tool_arguments (JSON object string; only available tools):
places: query (public category/needs), location (public city/country), max_results 1-5; hotel or itinerary.
route: origin, destination (public places), travel_mode DRIVE/WALK/TRANSIT/BICYCLE; transport.
matrix: origins (2-5), optional destinations (1-5), travel_mode; itinerary.
flights: origin/destination (explicit IATA), departure_date ISO, return_date ISO/null, trip_type one_way/round_trip, adults, children, infants, nonstop_only, max_journey_minutes, max_results <=3; transport. No guessed codes, dates or party counts.
Missing lookup facts -> clarify; unavailable tool -> specialist for general advice or explain unavailable. Never claim data was retrieved.
"""