"""Dedicated context task; no specialist or provider tools."""
from trip_planner.agents.context import ContextExtractionAgent
from trip_planner.models.conversation import ContextField, ContextExtractionProposal
from trip_planner.tasks.base import BaseTask


class ExtractContextTask(BaseTask):
    name = "extract_context"
    agent_class = ContextExtractionAgent
    output_model = ContextExtractionProposal
    expected_output = "Only explicit context updates with exact supporting quotes, or an empty update list."
    description = """
Extract a DELTA, not a new trip summary. Return only new, changed or explicitly
removed durable trip facts. A field already confirmed with the same value MUST
be omitted. If nothing changes, return an empty updates list.

Allowed fields: """ + ", ".join(f.value for f in ContextField) + """.

CONFIRMED CONTEXT (reference only; never quote or copy as new facts):
{confirmed_context}

EXTRACTION SCOPE (reference only, including current date and correction hint):
{extraction_scope}

LATEST USER MESSAGE (the ONLY evidence for updates):
{latest_message}

For each update, copy a nonempty contiguous phrase EXACTLY from the latest user
message into quote (maximum 500 characters). No paraphrase, no JSON key names,
no reconstructed sentence, no quote drawn from confirmed context. Then
normalize the values separately. Omit fields without supporting text.
Return ONLY requested corrections if retry_hint is supplied.

Scope:
- Keep origin/destination/country unchanged unless explicitly replaced, or
  fill a missing trip destination when the current request establishes it.
  Airport codes used for a flight lookup do not replace confirmed cities.
- Hotel/route lookup filters and excursion endpoints are task-specific, not
  persistent trip changes. Save accommodation/mobility preferences only when
  explicitly stated as durable preferences.
- For an itinerary request, capture explicitly selected base_city, itinerary_pace
  (e.g. relaxed), and named places_of_interest. A possible excursion is not a
  new destination; it can be a place of interest.
- Capture newly stated trip dates, hard limits, traveller counts and budget.
  Record exact departure and return separately as start_date and return_date.
  Quote each date independently. Reserve travel_window for flexible timing.
- Use strings for values: ISO dates, integer counts/ages, amount then ISO currency
  for budget, true/false for flight preferences. For minute limits convert to
  hours, retaining the original complete limit phrase as evidence.
- Count and age are separate fields. For a child, quote the full relevant phrase
  for each. Do not infer ages from counts. Do not repeat unchanged traveller details.
- An explicit selection of a listed candidate may use its exact name or ordinal
  as evidence. Never guess nationality, residency, or private identifiers.
- Clear=true only for an explicit removal. Do not output placeholders.

Before returning, check every quote against the latest message and omit
every unchanged value. Do not answer, route, or execute tools.
"""