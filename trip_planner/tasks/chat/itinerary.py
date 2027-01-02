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
When research_scope=activities_only, answer only the requested destination
activities using previous ideas where relevant. Return findings, no days or
cost_items, and do not propose a new day-by-day itinerary or invoke unrelated
specialists. Respect the confirmed party and preferences. Search only missing
facts; do not assert availability or suitability without support.
When research_scope=budget_estimate, answer only the requested cost question
using previous_findings. Keep days empty. Cover relevant categories (for a road
trip, fuel/tolls/parking rather than flights), number of nights, group size and
currency; make assumptions explicit. Distinguish source-reported prices from
illustrative ranges, calculate totals consistently, compare to confirmed budget
only when comparable. Do not request passports or repeat visa research; do not
claim live prices. Search only a material missing cost fact, within the existing
one-search budget.
If earlier hotel prices are supplied, do not silently replace them with a
cheaper accommodation estimate while implying the same hotel is included.
A generic accommodation target is an alternative-stay allocation, not a quote
for a named property. Do not assume a resort mentioned in a prior activity
question has been selected. Keep rate units, occupancy, meal inclusions and
child charges explicit; do not double count included meals or activities.
Use cost_items for all numerical budget estimates (also on revised day plans).
Each item is a whole-party, whole-trip category total, never per person or per
night: category (transport, accommodation, meals, activities, contingency,
other), minimum and maximum Money in the same currency, assumption and evidence_ids.
Use exactly one item per category. Use zero only for a genuinely free category,
not unknown costs. State room/night and inclusion assumptions without additional
money values or affordability judgments; omit unknown categories. Do not put
cost totals, price ranges or budget-fit claims in findings, limitations or days:
the application computes and renders them from cost_items. Do not invent live
prices; illustrative estimates are permitted with clear assumptions. 
Answer the requested activities, itinerary or trip-budget question, using supplied
previous findings when relevant. Earlier research marked reference only for newly supplied dates is historical context: never use its prices, flight timings, availability, road access or entry status as current facts. Retain relevant geographic planning ideas, qualify them and reconfirm date-sensitive claims. Do not rerun every specialist. Keep every explicitly requested place in actual day activities or routes, including on revisions. Never silently replace a requested destination with a closer alternative. If impossible, explain the trade-off and ask for permission. Preserve itinerary_pace. For every day plan with a total budget, populate cost_items covering applicable transport, rooms, meals and activities; distinguish illustrative allocations from researched estimates and disclose missing price data. Do not restate visa eligibility or driving law from weak sources; refer to prior specialist advice as preliminary. Prioritize the researched base city and regional journeys. For day-by-day
plans, use the requested duration and reasonable pace. For budget questions,
make rough allocations with clear assumptions, don't invent live prices or claim
budget compliance. Respect known eligibility constraints and avoid portraying
unverified transport or visa assumptions as confirmed. Search only material
missing facts. Use previous evidence IDs only when they support the same claim.
Populate days only for a requested day-by-day plan, within the requested trip duration, in chronological order, one entry per day. Use findings for other activities or budget questions. Do not duplicate days in findings. Do not recommend hotels or repeat earlier hotel research unless specifically requested; use the base city to plan only. Use maps_experience_places and maps_experience_route when available to inform activity selection and journey timing. When the user explicitly asks to consider live flights, call flight_search if available and all required inputs are confirmed. Otherwise state that live fares/timings were not checked. For other itineraries use flight_search only when materially relevant. Use the confirmed start_date and return_date separately; never infer the return date from duration_days, substitute another date, or silently change round-trip to one-way. Consider the arrival and departure timing when allocating days. Do not claim matrix-optimized ordering; direct Google Maps route matrices are separately routed by the Concierge (or debug /matrix).
Use two or three concise activities per day, with travel notes only where useful. Do not assume morning, afternoon or evening arrival or departure flights unless actual times were supplied or verified. Keep both travel days flexible if timings are unknown. For a revision, preserve the other compatible days and change only what was requested. Keep warnings material, not repetitive.
Keep internal evidence IDs only in the structured evidence fields, never in narrative text.
"""