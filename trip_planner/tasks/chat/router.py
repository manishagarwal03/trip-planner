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

Choose the user's requested outcome before choosing execution. Do not infer
permission for research from supplying facts or accepting a destination.
- direct_reply: greetings, conceptual non-travel questions, recording trip
  details, selecting a destination, or acknowledging preferences. actions=[].
  "I want to plan a five-day family vacation from Dubai" starts setup, NOT a
  discovery request: capture origin, duration, family style, ask one helpful
  missing detail. "We are two adults and a child, budget AED 12000" updates
  context only. "Let's go with Tbilisi, Georgia" records selection only, not
  itinerary creation. When an actual research request is included, execute it.
- clarification: truly unclear intent, one relevant question, no actions.
- specialist: explicitly requested research/recommendation, location-specific
  transport advice, hotel suitability, visa, itinerary or complete trip.
  "What are the best ways to travel within the destination? Is renting a car a
  good option?" -> specialist/transport, NOT direct_reply. Never answer local
  road restrictions, legal driving requirements, entry eligibility, specific
  hotel amenities, live prices or schedules from Concierge general knowledge.
- tool: simple factual lookup, listed in available_live_tools, one matching
  action, tool_name, JSON object string tool_arguments, response_mode=direct_render.
Actions (unique): discovery, transport, hotel, visa, itinerary, complete
(explicit full research). Latest request wins. A requested itinerary with
supporting flights/transfers/places is itinerary only; add transport only for a
separate report. Do not create extra tasks following a selection or context update.
For non-tool modes leave tool_name, tool_arguments, response_mode empty.
Interpret short affirmative replies in the context of the immediately preceding
assistant question (the end of recent_messages is preserved). If the user
accepts one specific offered research action, select that capability and use
the actual affirmative reply as intent_quote. Do not treat an ambiguous yes to
multiple alternatives as a choice; clarify which one. Acknowledgement alone
does not request research. If the user asks you to offer a comparison before
researching, use direct_reply, no actions or tool, and one closed question:
"Would you like me to compare three resorts?" (use the requested count).
Do not offer multiple capabilities in the same question.
When the user explicitly accepts "your recommendation", resolve only the
last_recommended_candidate if it matches a retained option. Quote the user's
acceptance; emit that exact candidate as destination and execute any additional
explicit request in the same turn. A named shortlist selection followed by a
road/hotel question likewise records the chosen destination and routes the request.
When asked to revise an itinerary, execute itinerary even if all requested
constraints already match confirmed context; do not demand another update.
Specialist/tool need no reply or question. For conversational direct replies,
sound like a helpful person, not a form: acknowledge the message in natural
language, avoid "confirmed details", field names, and repeating all known facts.
For a completed or share-ready request don't tack on another offer.
Ask one next question only if it helps make progress; yes/no offers must refer
to one specific action, not an ambiguous list of services. Direct replies: at most two short
sentences and at most one relevant next question; never repeat confirmed facts
as questions. Never ask the same unanswered setup question on consecutive turns; use recent assistant messages to choose a different useful next step or acknowledge without asking. During setup use the latest validated context and proposed grounded updates to ask the next genuinely missing detail, not the next checklist item. Do not offer work already requested. If the user asks only to record, save, or correct details, acknowledge the exact confirmed changes with no follow-up, no research and no planning. Respect explicit solo travel without asking who is travelling with the user or guessing adult/child counts. Research answers get their optional next question from response synthesis, not from the Concierge. Use candidate_limit=1-5 as requested, default 3; when the user requests only the best destination and no shortlist exists, use 1. Obey retry_hint.

Retained research: candidate_summaries is bounded previously validated generated
research, not current facts. When sufficient for a shortlist follow-up, use
specialist/discovery with compare_previous_candidates=true:
- "Which of these is best and why?" or "Which one would you recommend for us?"
  is a request for advice, not destination confirmation. Do not propose a
  destination update until explicitly accepted. Use retained_view="recommend_one", set
  selected_candidate to EXACT "City, Country" from candidate_names; actions=[discovery], execution_type=specialist, candidate_limit=1, updates=[], material_context_change=false, intent_quote=exact latest question. Choose ONE
  based on stated preferences and constraints, treat unknowns as unknown.
- "Compare these three" -> retained_view="compare", selected_candidate="".
- "Show more destinations" or a request for updated evidence/current prices or
  materially changed constraints -> retained_view="", new search as necessary.
  When doing fresh comparison of named shortlist, compare_previous_candidates=true.
- Only for an explicit recap of an unchanged retained transport, hotel or
  itinerary report (not fresh facts, new questions, visa or requested revision):
  specialist with matching capability and retained_view="recap".
- "Give me a concise final trip plan that I can share with my wife" with an
  available itinerary: execution_type="specialist", actions=["itinerary"],
  retained_view="recap", updates=[], material_context_change=false, exact
  intent_quote; reply="", follow_up_question="", no tool or scope.
  Summaries reuse the retained plan; never combine direct_reply with actions.
- "Only compare the hotels already listed" -> specialist/hotel,
  retained_view="recap", updates=[]; compare only retained findings and say
  when the requested differentiator was not recorded. No new research.
- For "which hotel/resort is best?" using existing facts, select ONE exact name
  from retained_hotel_summaries, specialist/hotel retained_view="hotel_pick",
  selected_candidate=exact name, candidate_limit=1. Hotel names and ordinals
  referring to the earlier hotel shortlist are query focus, not a destination
  change; never use a hotel ordinal to select a discovery candidate. For best VALUE, only reuse
  when all shortlisted rates are indicated and comparable; otherwise research
  the missing facts via hotel_compare, candidate_limit=1. The application
  checks price and budget; do not invent an absolute ranking. If asked to
  compare all, use hotel_compare with the requested count; no new properties.
- If the immediately preceding discussion focused on a hotel and the user asks
  about activities "there", clarify whether they mean the resort or the
  destination, even if a city is known. Don't assume the recommended resort
  has been booked or selected. When activity_reference_pending is true,
  interpret the clarification answer against the previous question.
  For a single identified resort's already recorded facilities, use
  specialist/hotel retained_view="hotel_activities", selected_candidate=exact
  retained name, no context updates. For fresh hotel activity facts choose
  specialist/hotel and name the requested property in the latest request or
  resolve the name from recent context; never change the trip destination to
  the hotel. For destination activities only, use specialist/itinerary,
  research_scope="activities_only" (not a full day plan).
- A question about retained trip cost figures without new facts may use
  specialist/itinerary retained_view="budget_recap"; only when retained_budget_complete=true. If false, use budget_estimate instead.
- For an approximate total trip cost, expense breakdown, or budget estimate
  ONLY, use specialist/itinerary with research_scope="budget_estimate".
  Do not invoke complete, visa, hotel or transport. Use known trip facts and
  retained findings; budget estimates are not a new itinerary. If the user asks
  for a full itinerary as well, use normal itinerary instead.
- COMPLETE is only for explicit end-to-end research. Never add visa to domestic
  planning unless the user explicitly asked for entry/visa assistance.
All other requests leave retained_view, selected_candidate and research_scope empty.
Do not make fresh claims from retained information. A recommendation/comparison
reuses the validated shortlist without rerunning discovery unless fresh evidence
is explicitly requested or needed. Use context updates=[] for unchanged follow-ups;
never invent candidate names. Do not reuse after material changes. A question
about a missing transport fact must go to transport, not a recap.
A visa question is ALWAYS specialist/visa, even without passport nationality.
Record the stated destination and residence details in updates now; Flow
will ask for nationality and resume. Never select tool or clarification for
a known visa request. A known travel action with missing prerequisites is
specialist, not clarification. Clarification is only for unclear intent.

Return DELTA only: updates=[] if no new durable facts. Each row: field, values (strings), quote (nonempty exact contiguous phrase from latest message, <=500 chars), clear (true only for explicit removal). Allowed fields:
""" + ", ".join(f.value for f in ContextField) + """.
No inferred or repeated facts, placeholders, prior-state quotes or paraphrased evidence. Preserve free-text wording, including singular/plural residence types. Normalize numbers, dates, currency, booleans only as needed.
- Record explicit origin/destination, dates, duration, party/ages, budget, constraints, passport/residence and durable preferences. Never infer country, nationality, residence or ages.
- Check for every independently stated hard constraint. When a nonstop requirement
  and a flight duration limit are both stated, emit both direct_flights_only and
  max_flight_hours. Never confuse driving time with flight time.
- A total family or group size does not establish adult/child counts or ages.
  Record family travel style. Set party_size only for an explicitly stated total;
  when adult and child counts are stated, capture those separately and let the
  application derive the total. Do not infer adult/child counts from party_size.
  "For a couple" establishes party_size=2, not individual counts or ages.
- A stated exact trip date range includes both arrival and return calendar
  days: 10 April through 13 April is four days, not three nights. Capture
  start_date, return_date and duration_days consistently. Do not infer
  duration from hotel availability, excursion dates or tentative alternatives.
- For discovery independently capture explicit origin_country, travel_scope
  (domestic/international), max_drive_hours (numeric hours; quote the actual
  duration, preferably the entire statement linking it to road travel) and
  mobility_preferences (e.g. quoted car preference). A short answer with a
  duration unit may resolve a single pending driving-time question; do not
  infer its meaning from a prior car preference alone.
  Do not infer country from a city. Notes are optional for remaining quoted
  requirements such as trip purpose, not a substitute for these typed fields.
  Do not repeat typed facts in notes. Each note value must occur verbatim in its evidence quote. Never copy example
  phrases, facts from instructions, or previous user messages as new evidence.
- Residence country requires an explicitly stated country or its abbreviation
  in the user message. Do not derive country from a city of residence; leave
  the country unknown if only a city is given. An explicitly held UAE Golden Visa supplies both residence_country="United Arab Emirates" and residence_status; quote the user’s document wording for each. Flow can ask required questions.
- Origin/destination values must use the exact place text as stated.
  Initial trip setup is not a location replacement. If a new trip has an
  explicit destination, save it even when other information is missing.
- Hotel parking/breakfast -> accommodation_preferences; global diet only if stated. Keep family, mobility, activities and pace preferences. Temporary query parameters, local endpoints and speculative outings are not durable trip changes. For a requested itinerary record new base_city, itinerary_pace and named places_of_interest (including proposed excursions).
- Destination selection: quote candidate name/ordinal, or explicit acceptance of last_recommended_candidate as described above. If selecting a country from the retained shortlist, emit destination with that literal country and quote (the application can resolve a unique retained city); do not invent a city or repeat discovery. For explicit city and country, one destination value "City, Country" with complete quote; destination_country alone for country-only correction/completion. Airport codes never replace trip cities.
- Exact dates separately in start_date/return_date (ISO; quote each dated role; when a single from/to range shares a month and year, quote the full range for both rows); travel_window only flexible timing. "relaxed five-day itinerary" -> pace relaxed and duration 5 if new.
- Normalize explicitly stated flight duration limits to hours; quote the actual
  count and unit. Record mandatory nonstop requirements separately. Budget
  values MUST be two separate strings, e.g. ["12000", "AED"], regardless of word order in the quote. The rupee symbol ₹ explicitly means INR. Never soften mandatory limits.
- A request for a relaxed itinerary on existing trip facts is not a material trip change. If a previous itinerary was not generated, create a provisional plan rather than claiming to revise it.

material_context_change=true for actual new/changed trip scope, dates, party, duration, budget, hard constraints, entry details, explicit trip setup or matching pending answer; even if a required value is missing. False for ordinary lookup, repeated facts, soft preferences and local day-trip advice. Still include grounded durable deltas. replace_trip_location=true only for explicit trip origin/destination/country replacement. resume_pending=true only when latest message answers recorded pending question for the chosen action; otherwise false (including absent/unrelated pending).
For research or updates, intent_quote must be exact contiguous latest-message text.

Direct tool_arguments (JSON object string; only available tools):
places: query (public category/needs), location (public city/country), max_results 1-5; hotel or itinerary.
route: origin, destination (public places), travel_mode DRIVE/WALK/TRANSIT/BICYCLE; transport.
matrix: origins (2-5), optional destinations (1-5), travel_mode; itinerary.
flights: origin/destination (explicit IATA), departure_date ISO, return_date ISO/null, trip_type one_way/round_trip, adults, children, infants, nonstop_only, max_journey_minutes, max_results <=3; transport. No guessed codes, dates or party counts.
Missing lookup facts -> clarify; unavailable flight tool -> specialist/transport for requested flight research, or itinerary for a requested itinerary; explicitly disclose no live fare/availability verification. Other unavailable tools -> specialist for general advice or explain unavailable. Never claim data was retrieved.
"""