"""Interpret the current message; never regenerate the whole trip state."""
from trip_planner.agents.router import ConversationRouterAgent
from trip_planner.models.conversation import ContextField, RouterDecision
from trip_planner.tasks.base import BaseTask


class UnderstandTurnTask(BaseTask):
    name = "understand_turn"
    agent_class = ConversationRouterAgent
    output_model = RouterDecision
    expected_output = "Only explicit context updates, current actions, an optional useful reply or clarification."
    description = """
LATEST USER MESSAGE (only authority for new intent):
{latest_message}
REFERENCE STATE:
{routing_context}

Return only explicit updates from this message. Allowed fields: """ + ", ".join(field.value for field in ContextField) + """.
Each update: field, values (strings), exact supporting quote including units/qualifiers, clear (only explicit removal).
Omit guesses, placeholders and unchanged fields. Budget values: amount then ISO currency.
"A nine-year-old child" supplies children_count=1 and children_ages=9. "Four hours" supplies 4 when it is a flight limit. "UAE Golden Visa" supplies residence_country=United Arab Emirates and residence_status=UAE Golden Visa. Use full supporting phrases.
From a city = origin for trip setup; to a place = destination. Country, base_city (hotel base), and places_of_interest (excursions) are distinct. A drive to Kazbegi does not replace an established trip destination. Hotel city is base_city, not a trip switch. Only a clear destination change replaces selected destination; provide destination_country if explicitly named or in the candidate list. Match a candidate by name or ordinal. Don't invent country, dates or headcount. Keep itinerary_pace separate from travel_style (family, solo, couple, friends, business).
Actions: discovery (destination suggestions/comparison); transport (requested route, flights, driving, mobility); hotel (accommodation); visa (entry rules); itinerary (activities/day plan/budget); complete (explicit full plan). Flight limits within discovery are constraints, not separate transport requests. Greeting, setup, preferences or selection alone: no actions. Current intent overrides history. intent_quote must quote the actual request. resume_pending only when current answer addresses pending clarification.
Use 1–5 candidates (default 3). If research is requested, omit reply and follow_up_question. Otherwise concise reply and at most one genuinely necessary question. Do not ask for information already supplied or repeat a question when the user gave partial details. Never record private identifiers.
"""