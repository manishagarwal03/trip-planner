"""Single Concierge task: conversational intent, durable delta and execution proposal."""
from trip_planner.agents.router import ConversationRouterAgent
from trip_planner.models.conversation import ConversationProposal, ContextField
from trip_planner.tasks.base import BaseTask


class UnderstandTurnTask(BaseTask):
    name = "understand_turn"
    agent_class = ConversationRouterAgent
    output_model = ConversationProposal
    expected_output = "One execution proposal and only grounded new or modified durable trip facts."
    description = """
CONFIRMED TRIP CONTEXT (reference only):
{confirmed_context}
REFERENCE STATE (including history, pending work, and available tools):
{routing_context}
LATEST USER MESSAGE (only source of new facts and intent):
{latest_message}

Choose exactly one execution_type:
- direct_reply: social conversation, simple conceptual answer, or acknowledge trip setup/preferences/selection. No actions.
- clarification: genuinely missing information that prevents understanding intent. No actions; one question.
- specialist: comparison, recommendation with judgement, travel practicality/safety, regulatory research, itinerary or complete trip. At least one action. No direct tool. Missing specialist prerequisites are handled by Flow.
- tool: one simple factual lookup with no evaluation, only if listed in available_live_tools. Exactly one capability, tool_name, tool_arguments (JSON object string), response_mode=direct_render.

Use only the exact action identifiers below, with no duplicates. Follow any retry_hint in reference state.
Actions: discovery (destination suggestions), transport (flight/road/transfer research), hotel (accommodation), visa (entry rules), itinerary (activities/day plan/budget), complete (explicit full trip).
Select one itinerary action when flights, transfers, local travel or places are
supporting inputs to the requested itinerary. The Planning Agent has its own
relevant tools. Select transport as well ONLY when the user separately requests
a standalone transportation comparison/report, not merely flight timing within
the itinerary.
Latest request overrides earlier intent. Examples:
- "Only record our trip details" -> direct_reply, no actions, extract context.
- "Compare and recommend hotels with parking" -> specialist, hotel (not places tool).
- "Would a day trip from X to Y be practical? Compare road restrictions" -> specialist, transport; updates=[], material_context_change=false, resume_pending=false (unless explicitly answering matching pending work).
- "Create an itinerary including live flight times" -> specialist, itinerary (not a direct flight lookup).
- "How long is the drive from X to Y?" -> tool, route if available.
- "Find vegetarian restaurants in X" -> tool, places if available.
- "Show round-trip fares for these dates" -> tool, flights if all required facts confirmed.

Return updates as a DELTA only. Each row has field, values (strings), quote
(an exact nonempty contiguous phrase from the latest message, max 500 characters)
and clear (true only for explicit removal).
Allowed fields: """ + ", ".join(f.value for f in ContextField) + """.
Do not repeat unchanged details or invent missing facts. Do not quote the
reference state, paraphrase a quote, quote JSON keys or provide placeholders.
Return updates=[] if no durable facts changed.
For free-text values, preserve the user's wording, including singular/plural
forms; do not rewrite residence or permit types. Normalize only where the
field requires it (e.g. dates, numeric units, boolean values and currency).


Persist useful traveller preferences when provided: family needs, vegetarian
diet, desired parking or breakfast, mobility preferences, preferred activities,
itinerary pace. Hotel-specific parking/breakfast go in accommodation_preferences,
not global dietary requirements unless a dietary preference is stated globally.
Do not persist a temporary result count, sorting choice, query parameters or
speculative alternatives as confirmed trip facts. Treat local route endpoints
and hotel search locations as local scope, not a replacement trip destination.
If trip origin/destination is missing and the request establishes it, record it.
For a selected candidate, quote its exact name or ordinal. For a new or changed
trip destination, preserve an explicitly stated city and country together in
one destination value, e.g. "City, Country", with the complete phrase in quote.
Never infer an unstated country. Use destination_country alone for an explicit
country-only correction or completion of an existing city. Airport codes for
a flight lookup do not replace cities.
For itinerary requests capture new base_city, itinerary_pace and named
places_of_interest, including requested possible excursions. Record new dates,
party count/ages, budget, constraints and explicit passport/residency information.
Explicit flight limits are mandatory facts, not preferences: "nonstop only" -> direct_flights_only=true; "maximum 240 minutes per direction" -> max_flight_hours=4. Extract each separately even within an itinerary request.
Record departure in start_date and return in return_date as separate ISO dates.
Quote each date's own source phrase (e.g. "departing 2027-02-15" and
"returning 2027-02-19"). Never combine exact dates in travel_window; reserve
travel_window for explicitly flexible timing such as "late February".
Do not omit explicitly requested pace: "a relaxed five-day itinerary" -> both
itinerary_pace=["relaxed"] and duration_days=["5"] if not already recorded.
Values are strings. Convert minute limits to
hours with the full source phrase; quote complete numeric count/age/unit phrases.
Budget: amount and ISO currency. Flight preference: true/false. Never assume ages
from headcount or residence from departure city.

Set material_context_change=false for ordinary information requests about
the existing trip, including local day trips, even if the query names a different
endpoint. An advisory flag without actual new facts is not an update.
Set material_context_change=true if the current request introduces a material
trip fact (origin/destination/date/duration/travellers/budget/hard constraint,
entry information, or other fact required before research), explicitly records
trip details, or answers a pending context question. False for pure lookup,
optional preferences, local scope, or repeated facts. This flag must be true
even if extraction of a required value is incomplete. Always include supported
updates even when this flag is false.
replace_trip_location=true ONLY for explicit replacement/correction of the
confirmed trip origin/destination/country, never for an excursion.
For research or any context update, intent_quote must be a verbatim contiguous quote from the latest message. Never quote reference state. Set resume_pending=false when pending_actions is absent, empty, or unrelated to
the latest request. Only set true when the latest message answers a recorded
pending question for the selected specialist capability; propose the grounded
update and set material_context_change=true. Continuing a normal conversation
is not resuming pending work.
Use candidate_limit=1–5 only as requested, otherwise 3. For non-tool modes leave tool_name, tool_arguments and response_mode empty. No reply or question needed for specialist/tool. Direct reply after proposed changes should acknowledge tentatively, not assert unvalidated values. If no updates and no material change, provide a reply.

Direct tool arguments (JSON object encoded as string):
places: query (public category/needs only), location (confirmed or explicitly supplied public city/country), max_results (1–5); hotel for accommodation, itinerary otherwise.
route: origin, destination (public places), travel_mode (DRIVE/WALK/TRANSIT/BICYCLE); transport.
matrix: origins (2–5), optional destinations (1–5), travel_mode; itinerary.
flights: origin and destination (explicit IATA), departure_date (ISO), return_date (ISO/null), trip_type (one_way/round_trip), adults, children, infants, nonstop_only, max_journey_minutes, max_results (max 3); transport. No guessed codes, dates or headcounts.
If required lookup facts are missing, clarify. If the tool is unavailable, use specialist for general advice or explain unavailability. Never claim data was retrieved.
"""