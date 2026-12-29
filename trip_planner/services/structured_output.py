"""Validate model proposals locally, independently of provider grammar."""
from decimal import Decimal, InvalidOperation
import re

from pydantic import ValidationError
from trip_planner.models.conversation import ContextField, ContextUpdate, ContextExtraction, ExecutionType, IntentProposal, ContextUpdateProposal, ConversationProposal, CombinedTurnDecision, Capability
from trip_planner.services.conversation_policy import _contains, _mentioned, _norm, _path, _OPTIONAL_CONTEXT_FIELDS, actionable_context_rejections, _value, is_additive_list_update
from trip_planner.services.country_names import exact_country_name


def safe_validation_errors(exc):
    """No model output, quote, arguments or other sensitive input in metrics."""
    if isinstance(exc, ValidationError):
        allowed = set(IntentProposal.model_fields) | set(ConversationProposal.model_fields) | set(ContextUpdateProposal.model_fields) | {"updates"}
        return [{"location": ".".join(str(part) if isinstance(part, int) or part in allowed
                                     else "<redacted>" for part in item["loc"]), "type": item["type"]}
                for item in exc.errors(include_input=False, include_context=False,
                                       include_url=False)[:12]]
    return [{"location": "output", "type": "invalid_structured_output"}]


def is_unchanged(row, context):
    """Discard exact no-ops only; never use old values to ground a new change."""
    if context is None or row.clear or not row.values:
        return False
    try:
        field = ContextField(row.field).value
    except ValueError:
        return False
    current = context
    for part in _path(field):
        current = getattr(current, part, None)
    if current is None:
        return False
    if field == "destination" and len(row.values) == 1 and "," in row.values[0]:
        city, country = row.values[0].rsplit(",", 1)
        canonical = exact_country_name(country.strip())
        return bool(canonical and context.destination_country
                    and _norm(context.destination_country) == _norm(canonical)
                    and _norm(current) == _norm(city))
    if field == "total_budget":
        try:
            return (len(row.values) == 2 and Decimal(row.values[0]) == current.amount
                    and _norm(row.values[1]) == _norm(current.currency))
        except (InvalidOperation, AttributeError):
            return False
    if isinstance(current, list):
        return [_norm(v) for v in current] == [_norm(v) for v in row.values]
    if len(row.values) != 1:
        return False
    if isinstance(current, (int, float, Decimal)) and not isinstance(current, bool):
        try:
            return Decimal(row.values[0]) == Decimal(str(current))
        except InvalidOperation:
            return False
    return _norm(current) == _norm(row.values[0])


def qualify_destination(row, message):
    """Recover only an explicit, unambiguous city-country pair in a grounded row.

    Not a geocoder or an intent detector. Do not scan unrelated message text,
    infer a country from a city, or change any other field.
    """
    if (row.field != "destination" or row.clear or len(row.values) != 1
            or "," in row.values[0] or not 1 <= len(row.quote) <= 500
            or not _contains(message, row.quote)):
        return row
    city = row.values[0].strip()
    if not city or exact_country_name(city):
        return row
    matches = list(re.finditer(r"(?<!\w)" + re.escape(city)
        + r"\s*,\s*([^,;.!?\n]+)", row.quote, re.IGNORECASE))
    if len(matches) != 1 or not exact_country_name(matches[0][1].strip()):
        return row
    # Preserve actual spacing/punctuation for the existing evidence check.
    return row.model_copy(update={"values": [matches[0][0].strip()]})


def normalize_legacy_date_range(row, proposal, message, context):
    """Repair only a grounded return date bundled with a separately grounded departure.

    Never derive a new departure from the model's range or treat history as
    evidence of a new date. Other exact-range proposals fail ordinary validation.
    """
    if row.field != "travel_window" or row.clear or len(row.values) != 1:
        return row
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})\s+(?:to|–|—)\s+(\d{4}-\d{2}-\d{2})", row.values[0])
    if not match or not _contains(message, row.quote):
        return row
    start, end = match.groups()
    if not re.search(r"\b(?:return(?:ing)?|return date)\s+(?:on\s+)?"
                     + re.escape(end) + r"\b", row.quote, re.I):
        return row
    if any(u.field == "return_date" for u in proposal.updates):
        return row
    starts = [u for u in proposal.updates if u.field == "start_date"]
    grounded = (len(starts) == 1 and not starts[0].clear
                and starts[0].values == [start] and start in starts[0].quote
                and _contains(message, starts[0].quote))
    if not starts and context is not None and context.start_date:
        grounded = context.start_date.isoformat() == start
    if grounded:
        return row.model_copy(update={"field": "return_date", "values": [end]})
    return row


def explicit_flight_rows(proposal, message):
    """Normalize only unambiguous standalone hard-limit clauses in a flight request.

    No semantic routing or general keyword extraction. Do not infer a limit
    from casual discussion, quotes, alternatives or negated requests.
    """
    if not any(a in {Capability.ITINERARY, Capability.TRANSPORT, Capability.COMPLETE} for a in proposal.actions):
        return []
    if not re.search(r"\b(?:live\s+(?:round[- ]trip\s+|one[- ]way\s+)?flights?|flight\s+search|find\s+flights?)\b", message, re.I):
        return []
    if re.search(r"\b(?:not|without|unless|except|either|or|prefer|if possible|optional|no need|skip|allow|allowed|acceptable|flexible|example)\b|[\"“”]", message, re.I):
        return []
    rows = []
    for clause in re.split(r"[,;.!?\n]", message):
        clause = clause.strip()
        if re.fullmatch(r"(?:non[- ]?stop|direct flights) only", clause, re.I):
            rows.append(ContextUpdateProposal(field="direct_flights_only", values=["true"], quote=clause))
        match = re.fullmatch(r"(?:maximum|max(?:imum)? of|at most)\s+(\d+(?:\.\d+)?\s+(?:minutes?|mins?|hours?|hrs?))\s+per direction", clause, re.I)
        if match:
            rows.append(ContextUpdateProposal(field="max_flight_hours", values=[match[1]], quote=clause))
    # Conflicting literal declarations are not a safe repair.
    return [r for r in rows if sum(x.field == r.field for x in rows) == 1]


def validate_context_rows(proposal, message, *, context=None, unchanged=None):
    accepted, rejected = [], []
    if isinstance(proposal, ConversationProposal):
        literal_rows = explicit_flight_rows(proposal, message)
        if literal_rows:
            fields = {r.field for r in literal_rows}
            # Literal, current-turn hard limits supersede contradictory model
            # rows. Other fields remain wholly model-owned.
            proposal = proposal.model_copy(update={"updates":
                literal_rows + [r for r in proposal.updates if r.field not in fields]})
    has_country_row = any(row.field == "destination_country" for row in proposal.updates)
    for index, row in enumerate(proposal.updates):
        row = normalize_legacy_date_range(row, proposal, message, context)
        if not has_country_row:
            row = qualify_destination(row, message)
        try:
            field = ContextField(row.field).value
        except ValueError:
            rejected.append({"field": "unknown_field", "reason": "invalid_field"})
            continue
        if index >= 24:
            rejected.append({"field": field, "reason": "too_many_updates"})
            continue
        if (field == "travel_window" and not row.clear
                and any(re.search(r"\b\d{4}-\d{2}-\d{2}\b", v) for v in row.values)):
            rejected.append({"field": field, "reason": "exact_dates_require_separate_fields"})
            continue
        if is_unchanged(row, context):
            if unchanged is not None:
                unchanged.append(field)
            continue
        if not 1 <= len(row.quote) <= 500:
            rejected.append({"field": field, "reason": "invalid_quote"})
            continue
        if not _contains(message, row.quote):
            rejected.append({"field": field, "reason": "ungrounded_quote"})
            continue
        try:
            accepted.append(ContextUpdate.model_validate(row.model_dump()))
        except ValidationError:
            rejected.append({"field": field, "reason": "invalid_update"})
    return ContextExtraction(updates=accepted), rejected



def merge_additive_review_rows(initial, reviewed, accepted_fields, current_date, pending_fields=()):
    """Merge newly grounded list values, never overwrite an accepted scalar.

    Both input sets have already passed current-message quote validation. Each
    appended row keeps its own evidence. Skip clear/replacement operations and
    fields with conflicting or invalid original rows. Preserve the 24-row cap.
    """
    rows = list(initial.updates)
    for row in reviewed.updates:
        field = row.field.value
        if field not in accepted_fields or not is_additive_list_update(row):
            continue
        previous = [item for item in rows if item.field == row.field]
        if not previous or not all(is_additive_list_update(item) for item in previous):
            continue
        try:
            _value(row, current_date, pending_fields)
            for item in previous:
                _value(item, current_date, pending_fields)
        except (ValueError, InvalidOperation, ValidationError):
            continue
        existing = {_norm(value) for item in previous for value in item.values}
        additional = []
        for value in row.values:
            key = _norm(value)
            if key not in existing:
                additional.append(value)
                existing.add(key)
        if additional and len(rows) < 24:
            rows.append(row.model_copy(update={"values": additional}))
    return ContextExtraction(updates=rows)


def normalize_research_proposal(proposal, context):
    """Resolve contradictory mode labels without inventing actions or tool calls.

    A known specialist capability with a clarification belongs to Flow, which
    owns prerequisites. Visa never has a concierge direct-tool interface.
    Keep all actual direct-tool arguments subject to the original contract.
    """
    changes = {}
    if (isinstance(proposal, ConversationProposal)
            and proposal.execution_type == "direct_reply" and proposal.actions
            and proposal.material_context_change and proposal.updates
            and not proposal.resume_pending and not proposal.replace_trip_location
            and not proposal.tool_name and not proposal.tool_arguments and not proposal.response_mode):
        # The explicit non-executing mode wins over a contradictory capability.
        # Grounding/validation of rows and the acknowledgement still belongs to
        # the ordinary Flow. Never authorize research on this ambiguous output.
        changes.update(actions=[], compare_previous_candidates=False, reply="", follow_up_question="")
    elif (proposal.actions == [Capability.VISA] and proposal.execution_type == "tool"):
        # There is no direct visa API; discard proposed arguments, never execute them.
        changes.update(execution_type=ExecutionType.SPECIALIST, reply="", follow_up_question="",
                       tool_name="", tool_arguments="", response_mode="")
    elif (proposal.actions and proposal.execution_type == "clarification"
          and not proposal.tool_name and not proposal.tool_arguments and not proposal.response_mode):
        changes.update(execution_type=ExecutionType.SPECIALIST, reply="", follow_up_question="")
    if (proposal.replace_trip_location and
            not any((context.origin, context.destination, context.destination_country))):
        changes["replace_trip_location"] = False
    return proposal.model_copy(update=changes) if changes else proposal


def needs_context_audit(proposal, context):
    """One accuracy-first review of new discovery requirements or missing visa scope."""
    if proposal.execution_type != "specialist":
        return False
    return ((proposal.actions == [Capability.DISCOVERY]
             and (proposal.material_context_change or not context.origin)
             and not proposal.compare_previous_candidates)
            or (Capability.VISA in proposal.actions and not context.destination))


def normalize_pending_proposal(proposal, pending_actions=()):
    """A model cannot resume work which is not pending for its capability."""
    if proposal.resume_pending and (
            proposal.execution_type != "specialist"
            or not any(p.action in proposal.actions for p in pending_actions)):
        return proposal.model_copy(update={"resume_pending": False})
    return proposal


def material_flag_only(proposal):
    """An advisory flag without a concrete delta is not a repair target.

    Valid pending answers and explicit location replacement remain mandatory.
    Call after normalizing the pending intent.
    """
    return bool(proposal.material_context_change and not proposal.updates
                and not proposal.resume_pending and not proposal.replace_trip_location)


def can_research_advisory_transport(proposal, task_input):
    """Allow scoped road advice without changing trip state or searching fares.

    A possible excursion is not a durable itinerary commitment. A false
    material flag plus grounded place-only rows must not trigger repair.
    Keep all other material rows and explicit changes on the normal path.
    """
    if not (proposal.material_context_change
            and not proposal.resume_pending and not proposal.replace_trip_location
            and proposal.execution_type == "specialist"
            and proposal.actions == [Capability.TRANSPORT]
            and task_input.context.destination
            and not explicit_flight_rows(proposal, task_input.message)
            and not any(p.action in proposal.actions for p in task_input.pending_actions)):
        return False
    if material_flag_only(proposal):
        return True  # existing read-only fallback
    # A second form seen in the full benchmark: an advisory excursion
    # with a place delta. Require explicit current-turn scope and grounded
    # rows; do not grant this fallback to mixed or ambiguous requests.
    message = task_input.message
    if (not re.search(r"\b(?:day trip|excursion)\b", message, re.I)
            or not _contains(message, proposal.intent_quote)
            or re.search(r"\b(?:flights?|fares?|airports?|nonstop|change|replace|switch|update|instead|budget|passport|visa|depart(?:ure|ing)?|return(?:ing)?|adults?|children|nights?)\b|\b\d{4}-\d{2}-\d{2}\b", message, re.I)):
        return False
    return bool(proposal.updates and all(
        row.field == "places_of_interest" and not row.clear
        and 1 <= len(row.quote) <= 500 and _contains(message, row.quote)
        and 1 <= len(row.values) <= 20
        and all(_mentioned(v, row.quote) for v in row.values)
        for row in proposal.updates
    ))


def material_change_requested(proposal):
    """Treat validated pending intent/location changes as material, even if flag is omitted.

    Call after normalize_pending_proposal when operating on a provider proposal.
    """
    return bool(proposal.material_context_change or proposal.resume_pending or proposal.replace_trip_location)


def combined_decision(proposal, context, *, pending_actions=(), validated=None, rejected=()):
    """Derive internal flags locally; provider only proposes intent, delta and materiality.

    With validated=None this checks the routing contract ahead of row validation.
    The returned preflight object is not used for execution.
    """
    proposal = normalize_research_proposal(proposal, context)
    proposal = normalize_pending_proposal(proposal, pending_actions)
    material = material_change_requested(proposal)
    if validated is None:
        fields = {row.field for row in proposal.updates}
        rows = []
    else:
        rows = validated.updates
        fields = {row.field.value for row in rows} | {
            row.get("field") for row in actionable_context_rejections(proposal, context, rejected)}
    required = bool(material or fields)
    optional = bool(
        not material and fields and fields <= _OPTIONAL_CONTEXT_FIELDS
        and proposal.execution_type == "specialist"
        and len(proposal.actions) == 1
        and proposal.actions[0] in {Capability.HOTEL, Capability.TRANSPORT}
        and context.destination
    )
    values = proposal.model_dump(exclude={"updates", "material_context_change"})
    # A repeated preference may reduce to an empty delta. Avoid claiming an
    # update was saved if nothing actually changed.
    if (validated is not None and not required and proposal.updates
            and proposal.execution_type == "direct_reply"):
        values["reply"] = "Those trip details are already recorded."
    return CombinedTurnDecision(**values, material_context_change=material,
        context_extraction_required=required, context_extraction_optional=optional, updates=rows)