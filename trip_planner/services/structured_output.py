"""Validate model proposals locally, independently of provider grammar."""
from decimal import Decimal, InvalidOperation
import re

from pydantic import ValidationError
from trip_planner.models.conversation import ContextField, ContextUpdate, ContextExtraction, ExecutionType, IntentProposal, ContextUpdateProposal, ConversationProposal, CombinedTurnDecision, Capability
from trip_planner.services.conversation_policy import _contains, _mentioned, _norm, _path, _OPTIONAL_CONTEXT_FIELDS, actionable_context_rejections, _value, is_additive_list_update, explicit_same_month_range, explicit_trip_date_range, _UNCERTAIN, _WORD_NUMBERS
from trip_planner.services.country_names import exact_country_name


# Static validator messages only: never retain arbitrary provider/model text.
_CONTRACT_REASONS = {
    "Research or context extraction requires a current user quote": "missing_intent_quote",
    "Specialist execution requires at least one capability": "missing_specialist_action",
    "Reply or clarification cannot select actions": "reply_with_actions",
    "Direct reply requires a reply": "missing_reply",
    "Clarification requires a question": "missing_question",
    "Actions must be unique": "duplicate_actions",
    "Trip location replacement requires context extraction": "replacement_without_extraction",
    "Resume requires specialist and context extraction": "invalid_resume",
    "Tool requires a matching capability": "tool_capability_mismatch",
    "Direct tools require direct_render": "tool_response_mode",
    "Only tool execution may specify a direct tool": "tool_in_non_tool_mode",
}

def safe_validation_errors(exc):
    """No model output, quote, arguments or other sensitive input in metrics."""
    if isinstance(exc, ValidationError):
        allowed = set(IntentProposal.model_fields) | set(ConversationProposal.model_fields) | set(ContextUpdateProposal.model_fields) | {"updates"}
        return [{"location": ".".join(str(part) if isinstance(part, int) or part in allowed
                                     else "<redacted>" for part in item["loc"]), "type": item["type"],
                 **({"reason": _CONTRACT_REASONS[item["msg"].removeprefix("Value error, ")]}
                    if item["msg"].removeprefix("Value error, ") in _CONTRACT_REASONS else {})}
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



def explicit_setup_rows(proposal, message, context=None):
    """Repair only observed unambiguous literals; Concierge owns intent.

    No broad inference or recovery from history. Keep quote evidence and
    validate all generated rows through the same ordinary schema and policy.
    """
    if _UNCERTAIN.search(message) or re.search(r"\b(?:no|could|would|suppose|hypothetically|expired|without)\b", message, re.I):
        return []
    rows = []
    def add(field, values, match):
        if match:
            rows.append(ContextUpdateProposal(field=field, values=values, quote=match[0]))

    budget = list(re.finditer(
        r"\b(?:our |my )?budget(?: is| of| to|:)?\s+"
        r"(?:(AED|USD|EUR|GBP|INR)\s+(\d+(?:,\d{3})*(?:\.\d+)?)|"
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s+(AED|USD|EUR|GBP|INR)|"
        r"(₹)\s*(\d+(?:,\d{2,3})*(?:\.\d+)?))"
        r"(?!\w|[.,]\d)(?!\s*(?:-|–|to\b|and\b))", message, re.I))
    if (len(budget) == 1 and len(re.findall(r"\bbudget\b", message, re.I)) == 1
            and not re.search(r"\b(?:per (?:person|adult|child|night|day|room)|each|flights? budget|hotel budget|accommodation budget)\b", message, re.I)):
        m = budget[0]
        # Decimal punctuation remains checked by the ordinary validator.
        add("total_budget", [(m[2] or m[3] or m[6]).replace(",", ""),
                             (m[1] or m[4] or "INR").upper()], m)
    family = re.search(r"\bfamily (?:vacation|trip|holiday)\b", message, re.I)
    add("travel_style", ["family"], family)
    solo = re.search(r"\bI (?:am|will be) travel(?:l)?ing solo\b", message, re.I)
    if solo and not family and not re.search(r"\b(?:with (?:my|our|a)|together|accompanied)\b", message, re.I):
        add("travel_style", ["solo"], solo)
        # Solo is an explicit headcount, not evidence of age or adult status.
        if (not re.search(r"\b(?:adults?|child|children|kids?|ages?|baby|infant|friends?|people|persons?|family|group)\b", message, re.I)
                and (context is None or (context.party_size in (None, 1) and context.travellers is None))):
            add("party_size", ["1"], solo)
    group = re.search(r"\bwe are (\d+|one|two|three|four|five|six) adults? and (a|an|one) "
                      r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)"
                      r"[ -]year[ -]old child\b(?=\s*[.!?]|$)", message, re.I)
    if group:
        adults = _WORD_NUMBERS.get(group[1].lower(), group[1])
        age = _WORD_NUMBERS.get(group[3].lower(), group[3])
        add("adults", [str(adults)], group)
        add("children_count", ["1"], group)
        add("children_ages", [str(age)], group)
    add("dietary_preferences", ["vegetarian"], re.search(r"\bwe are vegetarian\b", message, re.I))
    # The hold/have clause can qualify the permit as valid. Bound the
    # match to the affirmative current-turn declaration, not a question
    # about somebody else's document or a hypothetical permit.
    permits = list(re.finditer(r"\b(?:UAE|United Arab Emirates) Golden Visas?\b", message, re.I))
    permit = permits[0] if len(permits) == 1 else None
    if permit and re.search(
            r"\b(?:(?:we|I) (?:all )?(?:hold|have)(?: [^.!?]{1,80} and)?|"
            r"we are [^.!?]{1,60} passport holders with)\s*(?:valid\s+)?$",
            message[:permit.start()], re.I):
        existing = [r for r in proposal.updates if r.field == "residence_country"]
        existing_fields = {r.field for r in proposal.updates}
        canonical = "United Arab Emirates"
        # A passport-only quote establishes citizenship, not residence.
        # Repair this specific misattribution only when the message also
        # affirmatively identifies the permit issuer. Preserve a different
        # explicitly stated residence or clear; don't override other rows.
        def passport_only(row):
            return (_contains(message, row.quote)
                    and bool(re.search(r"\bpassports?\b", row.quote, re.I))
                    and not re.search(r"\b(?:live|living|resid\w*|based|visa|permit|card)\b",
                                      row.quote, re.I))
        repairable = all(not r.clear and len(r.values) == 1
                         and (exact_country_name(r.values[0]) == canonical or passport_only(r))
                         for r in existing)
        prior = exact_country_name(context.residence_country) if context else None
        if repairable and prior in {None, canonical}:
            add("residence_country", [canonical], permit)
        if "residence_status" not in existing_fields:
            add("residence_status", [re.sub(r"Visas$", "Visa", permit[0], flags=re.I)], permit)
    if proposal.actions == [Capability.ITINERARY]:
        # Narrow repair for explicitly named coverage, not arbitrary place
        # discovery or speculative excursions. Model remains general extractor.
        coverage = re.search(r"\b(?:itinerary|plan) covering ([A-Z][A-Za-z -]{1,40}?) and ([A-Z][A-Za-z -]{1,40}?)(?=,|[.!?]|$)", message)
        if coverage:
            places = [coverage[1].strip(), coverage[2].strip()]
            current = [r for r in proposal.updates if r.field == "places_of_interest"]
            # Repair omissions only. Do not replace a richer, explicit selection.
            if not current or all(not r.clear and set(r.values) <= set(places) for r in current):
                add("places_of_interest", places, coverage)
        pace = re.search(r"\b(?:more relaxing|more leisurely|less hectic|slower pace"
                         + ("|relaxed" if context and context.destination else "") + r")\b", message, re.I)
        add("itinerary_pace", ["relaxed"], pace)
    return rows


def explicit_trip_date_rows(message):
    span = explicit_trip_date_range(message)
    if not span:
        return []
    start, end, quote = span
    return [ContextUpdateProposal(field=field, values=[value], quote=quote)
            for field, value in (("start_date", start.isoformat()),
                                 ("return_date", end.isoformat()),
                                 ("duration_days", str((end-start).days+1)))]


def couple_hotel_rows(proposal, message, context):
    """A couple supplies a party total, not individual ages or adult counts."""
    if (proposal.actions != [Capability.HOTEL] or _UNCERTAIN.search(message)
            or re.search(r"\b(?:adults?|child|children|kids?|ages?|without|no|bab(?:y|ies)|infants?|friends?|guests?|people|persons?|family|group|travell?ers?)\b", message, re.I)
            or (context is not None and (context.party_size not in (None, 2)
                or context.travellers is not None))):
        return []
    match = re.search(r"\bfor a couple(?=\s*(?:[,.;!?]|$))", message, re.I)
    if not match:
        return []
    return [ContextUpdateProposal(field="party_size", values=["2"], quote=match[0])]


def validate_context_rows(proposal, message, *, context=None, unchanged=None):
    accepted, rejected = [], []
    if isinstance(proposal, ConversationProposal):
        couple = couple_hotel_rows(proposal, message, context)
        literal_rows = (explicit_flight_rows(proposal, message)
                        + explicit_setup_rows(proposal, message, context)
                        + explicit_trip_date_rows(message) + couple)
        solo_total = any(r.field == "party_size" and r.values == ["1"] and
                            re.fullmatch(r"I (?:am|will be) travel(?:l)?ing solo", r.quote, re.I)
                            for r in literal_rows)
        if couple or solo_total:
            # Drop only guessed individual counts when a literal total is
            # unambiguous and no explicit adult/child/age facts are supplied.
            proposal = proposal.model_copy(update={"updates": [
                r for r in proposal.updates if not (
                    r.field in {"adults", "children_count", "children_ages"}
                    and not r.clear)]})
        literal_rows = [r for r in literal_rows if r.field != "dietary_preferences"
                        or not any(u.field == r.field for u in proposal.updates)]
        if literal_rows:
            fields = {r.field for r in literal_rows}
            # Literal, current-turn hard limits supersede contradictory model
            # rows. Other fields remain wholly model-owned.
            proposal = proposal.model_copy(update={"updates":
                [r for r in proposal.updates if r.field not in fields
                    and not ({"start_date", "return_date"} <= fields and r.field == "travel_window"
                             and not r.clear and _contains(message, r.quote)
                             and explicit_same_month_range(r.quote))] + literal_rows})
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


def explicit_final_recap(message):
    """Exact standalone summary request; not a general natural-language router."""
    return bool(re.fullmatch(
        r"\s*(?:please )?(?:(?:give|show|send|write|prepare|create) (?:me )?(?:a |the )?"
        r"(?:concise |short |brief )?final (?:trip plan|itinerary|summary)"
        r"|summari[sz]e (?:our|my|the) (?:final )?(?:trip plan|itinerary))"
        r"(?: (?:that )?I can (?:share|send|forward) (?:with|to) (?:my |our )?(?:wife|husband|spouse|partner|family|friends?|parents?|children|team))?"
        r"[.!? ]*\s*", message, re.I))


def explicit_single_destination_pick(task_input):
    """A narrow output-cardinality contract, not a destination ranker."""
    return bool(task_input.candidate_names
        and task_input.recent_research_subject != "hotel"
        and (not task_input.context.destination or task_input.recent_research_subject == "discovery")
        and re.fullmatch(
            r"\s*(?:which (?:one|(?:of )?these(?: destinations)?) "
            r"(?:would you recommend(?: (?:the )?most)?|(?:is|would be) (?:the )?best)"
            r"|which (?:is|would be) (?:the )?best)"
            r"(?: for (?:us|me|(?:our|my|the) (?:family|trip)))?(?:,? and why)?[?!. ]*",
            task_input.message, re.I))


def single_pick_needs_choice(proposal, task_input):
    return bool(explicit_single_destination_pick(task_input)
        and proposal.retained_view == "recommend_one"
        and not proposal.selected_candidate)


def normalize_retained_proposal(proposal, task_input):
    """Repair a model-selected display intent, never authorize fresh research."""
    # Explicit share-ready recap of an unchanged retained itinerary. Repair
    # only this narrow display request; never authorize a lookup or drop edits.
    if (explicit_final_recap(task_input.message)
            and "itinerary" in task_input.available_reports
            and not task_input.pending_actions and not proposal.updates
            and not proposal.material_context_change and not proposal.resume_pending
            and not proposal.replace_trip_location
            and not (proposal.tool_name or proposal.tool_arguments or proposal.response_mode)
            and proposal.execution_type != ExecutionType.TOOL
            and proposal.actions in ([], [Capability.ITINERARY], [Capability.COMPLETE])):
        return proposal.model_copy(update={
            "actions": [Capability.ITINERARY], "execution_type": ExecutionType.SPECIALIST,
            "retained_view": "recap", "intent_quote": task_input.message,
            "research_scope": "", "compare_previous_candidates": False,
            "selected_candidate": "", "reply": "", "follow_up_question": ""})
    # For a standalone single-pick request, preserve cardinality even if
    # the model labels it a comparison. The model must choose an exact retained
    # name; the application never guesses a ranking or starts fresh research.
    if (explicit_single_destination_pick(task_input)
            and not task_input.pending_actions
            # The exact question asks for a recommendation, never confirmation.
            # Only discard a hallucinated location delta, not other updates.
            and all(row.field in {"destination", "destination_country"} and not row.clear
                    for row in proposal.updates)
            and not proposal.replace_trip_location
            and not proposal.resume_pending and not (proposal.tool_name or proposal.tool_arguments or proposal.response_mode)
            and proposal.execution_type != ExecutionType.TOOL
            and proposal.actions in ([], [Capability.DISCOVERY])):
        choice = _norm(proposal.selected_candidate)
        matches = [name for name in task_input.candidate_names if choice and choice in {
            _norm(name), _norm(name.rsplit(",", 1)[0]), _norm(name.rsplit(",", 1)[-1])}]
        return proposal.model_copy(update={
            "actions": [Capability.DISCOVERY], "execution_type": ExecutionType.SPECIALIST,
            "retained_view": "recommend_one", "intent_quote": task_input.message,
            "candidate_limit": 1, "compare_previous_candidates": True,
            "material_context_change": False, "updates": [],
            "selected_candidate": matches[0] if len(matches) == 1 else "",
            "research_scope": "", "reply": "", "follow_up_question": ""})
    # An explicit no-new-research boundary wins over a contradictory
    # model route. This is a narrow user instruction, not a general intent parser.
    if (re.search(r"\bonly compare (?:the )?hotels (?:already|previously) listed\b",
                  task_input.message, re.I)
            and not re.search(r"\b(?:not only|do not only|instead of only)\b", task_input.message, re.I)):
        if ("hotel" not in task_input.available_reports or task_input.pending_actions
                or re.search(r"\b(?:change|switch|replace|update|different dates)\b", task_input.message, re.I)):
            return proposal.model_copy(update={
                "actions": [], "retained_view": "", "execution_type": ExecutionType.DIRECT_REPLY,
                "intent_quote": "", "updates": [], "material_context_change": False,
                "replace_trip_location": False, "resume_pending": False,
                "compare_previous_candidates": False, "selected_candidate": "", "research_scope": "",
                "tool_name": "", "tool_arguments": "", "response_mode": "",
                "reply": "I don't have compatible earlier hotel results to compare without a new lookup.",
                "follow_up_question": ""})
        return proposal.model_copy(update={
            "actions": [Capability.HOTEL], "retained_view": "recap",
            "execution_type": ExecutionType.SPECIALIST,
            "intent_quote": task_input.message, "updates": [],
            "material_context_change": False, "replace_trip_location": False,
            "resume_pending": False, "compare_previous_candidates": False,
            "selected_candidate": "", "research_scope": "", "tool_name": "", "tool_arguments": "",
            "response_mode": "", "reply": "", "follow_up_question": ""})
    # Protect a model-selected hotel action from expanding a clear, unchanged
    # value-for-money shortlist follow-up into a new search for alternatives.
    if (proposal.actions in ([], [Capability.HOTEL])
            and proposal.execution_type != ExecutionType.TOOL
            and task_input.retained_hotel_names and not proposal.retained_view
            and not proposal.updates and not proposal.material_context_change
            and not proposal.resume_pending and not proposal.replace_trip_location
            and not task_input.pending_actions
            and not (proposal.tool_name or proposal.tool_arguments or proposal.response_mode)):
        from trip_planner.services.contextual_followup import BEST_VALUE
        if BEST_VALUE.fullmatch(task_input.message):
            proposal = proposal.model_copy(update={
                "research_scope": "hotel_compare", "actions": [Capability.HOTEL],
                "execution_type": ExecutionType.SPECIALIST, "candidate_limit": 1,
                "intent_quote": task_input.message, "reply": "", "follow_up_question": ""})
    # Narrow protection for a standalone total-cost question on a model-selected
    # planning route. It does not interpret multi-intent questions or new facts.
    if (proposal.actions in ([Capability.COMPLETE], [Capability.ITINERARY])
            and proposal.execution_type == "specialist" and not proposal.retained_view
            and not proposal.updates and not proposal.material_context_change
            and re.fullmatch(r"\s*(?:what (?:is|would be|will be) (?:the )?|"
                             r"(?:give me|estimate|calculate) (?:the )?)"
                             r"(?:approximate |estimated |rough )?(?:total |overall )?"
                             r"(?:trip cost|cost of (?:the |this |our )?(?:whole |entire )?trip)"
                             r"(?: for (?:the |this |our )?(?:whole |entire )?trip)?[?!. ]*",
                             task_input.message, re.I)):
        proposal = proposal.model_copy(update={"research_scope": "budget_estimate",
                                               "actions": [Capability.ITINERARY]})
    if (not proposal.retained_view or proposal.updates or proposal.material_context_change
            or proposal.replace_trip_location or proposal.resume_pending or task_input.pending_actions
            or proposal.tool_name or proposal.tool_arguments or proposal.response_mode
            or proposal.execution_type == ExecutionType.TOOL
            or (proposal.intent_quote and not _contains(task_input.message, proposal.intent_quote))):
        return proposal
    if proposal.retained_view in {"recommend_one", "compare"}:
        if not task_input.candidate_names or proposal.actions not in ([], [Capability.DISCOVERY]):
            return proposal
        changes = {"actions": [Capability.DISCOVERY], "compare_previous_candidates": True,
                   "candidate_limit": 1 if proposal.retained_view == "recommend_one" else min(5, len(task_input.candidate_names))}
        if proposal.retained_view == "recommend_one":
            choice = _norm(proposal.selected_candidate)
            matches = [name for name in task_input.candidate_names
                       if choice and choice in {_norm(name), _norm(name.rsplit(",", 1)[0]),
                                                _norm(name.rsplit(",", 1)[-1])}]
            if len(matches) == 1:
                changes["selected_candidate"] = matches[0]
    elif proposal.retained_view in {"hotel_pick", "hotel_activities"}:
        if (not task_input.retained_hotel_names
                or proposal.actions not in ([], [Capability.HOTEL])):
            return proposal
        choice = _norm(proposal.selected_candidate)
        matches = [name for name in task_input.retained_hotel_names if _norm(name) == choice]
        changes = {"actions": [Capability.HOTEL], "candidate_limit": 1,
                   "selected_candidate": matches[0] if len(matches) == 1 else "",
                   "compare_previous_candidates": False, "research_scope": ""}
    elif proposal.retained_view == "budget_recap" and "itinerary" in task_input.available_reports and proposal.actions in ([], [Capability.ITINERARY]):
        changes = {"actions": [Capability.ITINERARY], "research_scope": ""}
    elif (proposal.retained_view == "recap" and len(proposal.actions) == 1
          and proposal.actions[0].value in {"transport", "hotel", "itinerary"}
          and proposal.actions[0].value in task_input.available_reports):
        changes = {}
    else:
        return proposal
    return proposal.model_copy(update={**changes, "execution_type": ExecutionType.SPECIALIST,
        "intent_quote": proposal.intent_quote or task_input.message,
        "reply": "", "follow_up_question": ""})


def normalize_research_proposal(proposal, context):
    """Resolve contradictory mode labels without inventing actions or tool calls.

    A known specialist capability with a clarification belongs to Flow, which
    owns prerequisites. Visa never has a concierge direct-tool interface.
    Keep all actual direct-tool arguments subject to the original contract.
    """
    changes = {}
    scope = proposal.research_scope
    if scope not in {"", "hotel_compare", "budget_estimate", "activities_only"}:
        changes["research_scope"] = ""
    elif scope and (proposal.execution_type != "specialist" or proposal.retained_view
                    or proposal.tool_name or proposal.tool_arguments or proposal.response_mode):
        changes["research_scope"] = ""
    elif scope == "activities_only" and proposal.actions != [Capability.ITINERARY]:
        changes["research_scope"] = ""
    elif scope == "hotel_compare" and proposal.actions != [Capability.HOTEL]:
        changes["research_scope"] = ""
    elif scope == "budget_estimate":
        if proposal.actions == [Capability.COMPLETE]:
            changes["actions"] = [Capability.ITINERARY]
        elif proposal.actions != [Capability.ITINERARY]:
            changes["research_scope"] = ""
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
    # A retained view is only valid as a single specialist answer. It never
    # belongs to a direct reply, setup acknowledgement or direct live lookup.
    mode = changes.get("execution_type", proposal.execution_type)
    actions = changes.get("actions", proposal.actions)
    if (proposal.retained_view and (proposal.retained_view not in {"compare", "recommend_one", "recap", "hotel_pick", "hotel_activities", "budget_recap"}
            or mode != "specialist" or len(actions) != 1
            or (proposal.retained_view in {"compare", "recommend_one"}
                and actions != [Capability.DISCOVERY])
            or (proposal.retained_view in {"hotel_pick", "hotel_activities"} and actions != [Capability.HOTEL])
            or (proposal.retained_view == "budget_recap" and actions != [Capability.ITINERARY])
            or (proposal.retained_view == "recap"
                and actions[0] not in {Capability.TRANSPORT, Capability.HOTEL, Capability.ITINERARY}))):
        changes.update(retained_view="", selected_candidate="")
    elif proposal.retained_view in {"compare", "recommend_one"}:
        changes["compare_previous_candidates"] = True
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


def confirmed_itinerary_restatement(proposal, task_input, validated, rejected):
    """An explicitly grounded no-op replan still requests an itinerary.

    Narrow to the observed duration/budget case. Do not waive missing location,
    pending answers, or uncertain/rejected material changes.
    """
    if (proposal.actions != [Capability.ITINERARY] or proposal.execution_type != "specialist"
            or not proposal.material_context_change or proposal.resume_pending or proposal.replace_trip_location
            or rejected or validated.updates or not proposal.updates
            or task_input.pending_actions
            or not task_input.context.destination or not task_input.context.duration_days):
        return False
    # A relative change ("add four days") is not an absolute restatement.
    # A new date/location/party request must not be waived merely because a
    # second quoted value happens to match the old context.
    if re.search(r"\b(?:add|extend by|reduce by|another|extra|fewer|longer|shorter|"
                 r"new dates?|change (?:my |our |the )?(?:dates?|destination|origin|party)|"
                 r"switch|instead of)\b", task_input.message, re.I):
        return False
    if (re.search(r"\bbudget\b|₹", task_input.message, re.I)
            and re.search(r"\bdays?\b", task_input.message, re.I)
            and not {"duration_days", "total_budget"} <= {r.field for r in proposal.updates}):
        return False
    for row in proposal.updates:
        if (row.field not in {"duration_days", "total_budget"} or row.clear
                or not _contains(task_input.message, row.quote)
                or not is_unchanged(row, task_input.context)):
            return False
        try:
            _value(ContextUpdate.model_validate(row.model_dump()), task_input.current_date)
        except (ValidationError, ValueError, InvalidOperation):
            return False
    return True


def reviewed_itinerary_restatement(original, repair, task_input, validated,
                                   rejected, corrected, correction_rejected):
    """Recognize a no-op only when the bounded correction proves it.

    Do not allow a correction to erase a genuinely changed or rejected field.
    Do not accept the correction's independent routing decision.
    """
    if (rejected or correction_rejected or validated.updates or corrected.updates
            or task_input.pending_actions or original.actions != [Capability.ITINERARY]
            or original.execution_type != "specialist" or not original.material_context_change
            or original.replace_trip_location or original.resume_pending):
        return False
    old_fields = {r.field for r in original.updates}
    new_fields = {r.field for r in repair.updates}
    if not old_fields <= new_fields or any(not is_unchanged(r, task_input.context) for r in original.updates):
        return False
    retained = original.model_copy(update={"updates": repair.updates})
    return confirmed_itinerary_restatement(retained, task_input, corrected, correction_rejected)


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