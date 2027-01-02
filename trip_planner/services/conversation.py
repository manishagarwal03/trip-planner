"""Deterministic turn policy, state invalidation, validation and rendering."""
import re
from trip_planner.models.conversation import (
    Capability, ConversationState, DiscoveryReport, Finding, TripContext,
    SpecialistReport, TurnDecision, PendingAction,
)
from trip_planner.models.transportation import TransportationReport, TransportationMode
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.models.visa import VisaResearchReport
from trip_planner.models.plan import ItineraryReport
from trip_planner.services.candidate_validation import normalize_country, normalize_text
from trip_planner.services.research import ResearchSession
from trip_planner.services.conversation_policy import excluded_keys, _mentioned
from trip_planner.services.visa_authority import official_entry_source, authority_domains


def prune_evidence(state: ConversationState) -> None:
    keep = {eid for c in state.discoveries for eid in
            c.evidence_ids + c.duration_evidence_ids + c.nonstop_evidence_ids + c.drive_evidence_ids}
    keep.update(state.origin_country_evidence_ids)
    for report in state.reports.values():
        for item in report_findings(report):
            keep.update(item.evidence_ids)
    state.evidence = [e for e in state.evidence if e.evidence_id in keep]


DATE_REFERENCE = ("Earlier research is reference only for the newly supplied dates. "
                  "Reconfirm prices, availability, schedules, access and entry conditions.")

def _date_reference(report):
    # Do not carry an old primary journey quote or nightly price as a current
    # estimate. Free text may still contain historical details: mark the whole report.
    changes = {"limitations": [DATE_REFERENCE] + [x for x in report.limitations if x != DATE_REFERENCE]}
    if isinstance(report, TransportationReport):
        changes["primary_options"] = []
    if isinstance(report, HotelResearchReport):
        changes["hotels"] = [h.model_copy(update={"estimated_nightly_price": None,
            "price_basis": None, "price_evidence_ids": []}, deep=True) for h in report.hotels]
    return report.model_copy(update=changes, deep=True)


def apply_context(state: ConversationState, new_context: TripContext) -> list[str]:
    """Invalidate reports only when a relevant assumption changes."""
    old = state.context
    changed = {key for key in type(old).model_fields
               if getattr(old, key) != getattr(new_context, key)}
    invalidate = set()
    clear_discovery = False
    if changed & {"destination", "destination_country"}:
        same_country = bool(old.destination_country and new_context.destination_country
                            and normalize_country(old.destination_country) ==
                            normalize_country(new_context.destination_country))
        if same_country:
            invalidate.update(("transport", "hotel", "itinerary"))
            # Country -> city refinement does not invalidate a previously
            # researched route if that route explicitly includes the new base.
            transport = state.reports.get("transport")
            if (normalize_text(old.destination or "") == normalize_text(old.destination_country)
                and isinstance(transport, TransportationReport)
                and any(normalize_text(new_context.destination or "") in
                        {normalize_text(j.origin), normalize_text(j.destination)}
                        for j in transport.regional_journeys)):
                invalidate.discard("transport")
        else:
            invalidate.update(state.reports)
    if "base_city" in changed:
        invalidate.update(("hotel", "itinerary"))
        # Adding an accommodation base is not changing the researched trip.
        # A real replacement may invalidate origin-specific route research.
        if old.base_city and normalize_text(old.base_city) != normalize_text(new_context.base_city or ""):
            invalidate.add("transport")
    if changed & {"places_of_interest", "itinerary_pace"}:
        invalidate.add("itinerary")
    # Initial dates refine the same otherwise unchanged trip. A later date
    # change (or a changed duration/party/scope) still invalidates normally.
    first_dates = bool(changed & {"start_date", "return_date"}) and not any(
        (old.start_date, old.return_date, old.travel_window)) and changed <= {
        "start_date", "return_date", "travel_window"}
    if first_dates:
        invalidate.add("itinerary")
        for key in ("transport", "hotel", "visa"):
            report = state.reports.get(key)
            if isinstance(report, (TransportationReport, HotelResearchReport, VisaResearchReport)):
                state.reports[key] = _date_reference(report)
            elif report is not None:
                invalidate.add(key)
    if not first_dates and changed & {"start_date", "return_date", "travel_window"}:
        invalidate.update(("transport", "hotel", "visa", "itinerary"))
        clear_discovery = True
    if changed & {"origin", "origin_country", "travel_scope", "max_drive_hours", "party_size", "duration_days", "travellers"}:
        invalidate.update(("transport", "hotel", "visa", "itinerary"))
        clear_discovery = True
    if changed & {"passport_nationalities", "residence_country", "residence_status"}:
        invalidate.update(("visa", "itinerary"))
    if "constraints" in changed:
        if old.constraints.excluded_countries != new_context.constraints.excluded_countries:
            clear_discovery = True
            if new_context.destination_country and normalize_country(new_context.destination_country) in excluded_keys(new_context.constraints.excluded_countries):
                invalidate.update(state.reports)
        if old.constraints.total_budget != new_context.constraints.total_budget:
            invalidate.update(("transport", "hotel", "itinerary"))
            clear_discovery = True
        if (old.constraints.max_flight_hours, old.constraints.direct_flights_only) != (
                new_context.constraints.max_flight_hours, new_context.constraints.direct_flights_only):
            invalidate.update(("transport", "itinerary"))
            clear_discovery = True
    if "preferences" in changed:
        if old.preferences.dietary_preferences != new_context.preferences.dietary_preferences:
            invalidate.update(("hotel", "itinerary"))
        if (old.preferences.travel_style, old.preferences.priority, old.preferences.preferred_activities,
            old.preferences.preferred_countries, old.preferences.direct_flights_preferred) != (
                new_context.preferences.travel_style, new_context.preferences.priority,
                new_context.preferences.preferred_activities, new_context.preferences.preferred_countries,
                new_context.preferences.direct_flights_preferred):
            invalidate.update(("transport", "hotel", "itinerary"))
            clear_discovery = True
    if "accommodation_preferences" in changed:
        invalidate.update(("hotel", "itinerary"))
    if "mobility_preferences" in changed:
        invalidate.update(("transport", "itinerary"))
        clear_discovery = True
    if "notes" in changed:
        clear_discovery = True
        invalidate.update(("transport", "hotel", "visa", "itinerary"))
    # Narrow compatibility rule: a budget/duration revision alone changes
    # affordability and planning, not the identity of the shortlisted stays.
    # Preserve only property facts and indicative per-night prices; drop
    # previous rankings, price-fit prose, and arbitrary report findings.
    # A date, party, destination or other changed constraint still follows
    # the existing stricter invalidation policy.
    budget_only_constraints = ("constraints" not in changed or
        old.constraints.model_dump(exclude={"total_budget"}) ==
        new_context.constraints.model_dump(exclude={"total_budget"}))
    budget_duration_revision = bool(changed) and changed <= {"constraints", "duration_days"} and budget_only_constraints
    if budget_duration_revision:
        hotel = state.reports.get("hotel")
        if isinstance(hotel, HotelResearchReport) and hotel.hotels:
            from trip_planner.services.budget import _COST
            retained = [h.model_copy(update={
                "rationale": "Previously shortlisted property; reassess against your revised trip.",
                "limitations": list(dict.fromkeys([*[
                    x for x in h.limitations if not _COST.search(x)],
                    "Reconfirm room occupancy, rates, inclusions and availability."]))}, deep=True)
                for h in hotel.hotels]
            state.reports["hotel"] = HotelResearchReport(hotels=retained, limitations=list(dict.fromkeys([
                *([DATE_REFERENCE] if DATE_REFERENCE in hotel.limitations else []),
                *[x for x in hotel.limitations if not _COST.search(x)],
                "Earlier shortlist retained for reference; previous budget-fit judgments do not apply."])))
            invalidate.discard("hotel")
        transport = state.reports.get("transport")
        if isinstance(transport, TransportationReport) and (transport.local_mobility_options or transport.regional_journeys):
            # Do not retain old fare, timing, restrictions or unrelated cost
            # claims for the primary journey. Retain ONLY a neutral reference
            # to regional route endpoints? Keep no price-bearing typed sections:
            # local journeys have free text and can contain dates/rates, so
            # exclude them unless the budget alone changed.
            if "duration_days" not in changed:
                state.reports["transport"] = TransportationReport(
                    local_mobility_options=transport.local_mobility_options,
                    regional_journeys=transport.regional_journeys,
                    restrictions=transport.restrictions,
                    limitations=list(dict.fromkeys([*transport.limitations,
                        "Earlier local mobility research is reference only; reassess costs and verify access."])))
                invalidate.discard("transport")
    removed = []
    for key in list(state.reports):
        if key in invalidate:
            del state.reports[key]
            removed.append(key)
    if clear_discovery and state.discoveries:
        state.discoveries.clear()
        removed.append("discovery")
    if changed & {"origin", "origin_country"}:
        state.origin_country_evidence_ids = []
    if changed:
        state.recent_research_subject = None
        state.recent_hotel_candidate = None
        state.activity_reference_pending = False
    state.context = new_context
    prune_evidence(state)
    return removed



def merge_retained_report(previous, current):
    """Preserve untouched report sections for an unchanged validated trip.

    Store only validated typed outputs. Render the current report separately.
    Only transportation has independent reusable sections; other report types
    are replaced as before. Live results
    never reach this function; context invalidation happens before research.
    """
    if not isinstance(previous, TransportationReport) or not isinstance(current, TransportationReport):
        return current
    # Merge only compatible known sections. A nonempty newer subsection
    # replaces matching items rather than mixing old/new claim evidence.
    def merge_items(old, new, key):
        items, seen = [], set()
        for item in list(new) + list(old):
            identity = key(item)
            if identity not in seen:
                items.append(item.model_copy(deep=True))
                seen.add(identity)
        return items[:16]
    def title(item): return normalize_text(item.title)
    def norm(v): return normalize_text(str(v))
    changes = {"findings": merge_items(previous.findings, current.findings, title)}
    changes.update(
        primary_options=merge_items(previous.primary_options, current.primary_options,
            lambda x: (x.mode, norm(x.departure_hub), norm(x.arrival_hub))),
        local_mobility_options=merge_items(previous.local_mobility_options, current.local_mobility_options,
            lambda x: x.mode),
        regional_journeys=merge_items(previous.regional_journeys, current.regional_journeys,
            lambda x: (norm(x.origin), norm(x.destination))),
        restrictions=merge_items(previous.restrictions, current.restrictions, title))
    limitations = list(dict.fromkeys(current.limitations + previous.limitations))
    if DATE_REFERENCE in limitations:
        limitations = [DATE_REFERENCE] + [x for x in limitations if x != DATE_REFERENCE]
    changes["limitations"] = limitations[:16]
    return type(current).model_validate(current.model_copy(update=changes, deep=True).model_dump())


def domestic_trip(ctx: TripContext) -> bool:
    """Use confirmed scope/countries only; conflicting facts never imply domestic."""
    if ctx.origin_country and ctx.destination_country:
        same = normalize_country(ctx.origin_country) == normalize_country(ctx.destination_country)
        return same and ctx.travel_scope != "international"
    return ctx.travel_scope == "domestic"


def resolve_route(decision: TurnDecision, request: str = ""):
    """Return accepted actions and explicit, resumable prerequisite blocks."""
    ctx = decision.context
    actions = list(dict.fromkeys(decision.actions))
    if Capability.COMPLETE in actions:
        actions.remove(Capability.COMPLETE)
        if ctx.destination:
            actions.extend([Capability.TRANSPORT, Capability.HOTEL, Capability.ITINERARY])
            if not domestic_trip(ctx):
                actions.append(Capability.VISA)
        else:
            actions.append(Capability.DISCOVERY)
    wanted = set(actions)
    accepted, pending = [], []
    for action in (Capability.DISCOVERY, Capability.TRANSPORT, Capability.HOTEL,
                   Capability.VISA, Capability.ITINERARY):
        if action not in wanted:
            continue
        field = question = None
        if action == Capability.DISCOVERY and not ctx.origin:
            field, question = "origin", "Where will you be travelling from?"
        elif action != Capability.DISCOVERY and not ctx.destination:
            field, question = "destination", "Which destination would you like to explore?"
        elif (action != Capability.DISCOVERY and ctx.destination_country
              and normalize_country(ctx.destination_country) in excluded_keys(ctx.constraints.excluded_countries)):
            field, question = "constraints", "This destination is excluded. Would you like to change that constraint?"
        elif action == Capability.VISA and not ctx.passport_nationalities:
            field, question = "passport_nationalities", "What passport nationality or nationalities apply to the travellers?"
        elif action == Capability.ITINERARY and not ctx.duration_days:
            field, question = "duration_days", "How many days would you like the itinerary to cover?"
        if field:
            pending.append(PendingAction(action=action, required_field=field, question=question,
                                         request=request, candidate_limit=decision.candidate_limit))
        else:
            accepted.append(action)
    return accepted, pending


def resolve_actions(decision: TurnDecision) -> tuple[list[Capability], list[str]]:
    accepted, pending = resolve_route(decision)
    return accepted, list(dict.fromkeys(p.question for p in pending))


def validate_discovery(report: DiscoveryReport, ctx: TripContext,
                       session: ResearchSession, limit: int = 3, *, comparison_candidates=None) -> DiscoveryReport:
    excluded = excluded_keys(ctx.constraints.excluded_countries)
    seen = set()
    accepted = []
    allowed = None if comparison_candidates is None else {
        (normalize_text(c.city_or_region), normalize_country(c.country))
        for c in comparison_candidates}
    for c in report.candidates:
        key = (normalize_text(c.city_or_region), normalize_country(c.country))
        if key in seen or key[1] in excluded or (allowed is not None and key not in allowed):
            continue
        if (ctx.origin_country and ctx.travel_scope and
                ((key[1] == normalize_country(ctx.origin_country)) != (ctx.travel_scope == "domestic"))):
            continue
        seen.add(key)
        c.drive_evidence_ids = session.valid_ids(c.drive_evidence_ids, {"search", "extract"})
        if not c.drive_evidence_ids:
            c.estimated_drive_hours = None
        if (ctx.max_drive_hours is not None and c.estimated_drive_hours is not None
                and c.estimated_drive_hours > ctx.max_drive_hours):
            continue
        c.evidence_ids = session.valid_ids(c.evidence_ids, {"search", "extract"})
        c.duration_evidence_ids = session.valid_ids(c.duration_evidence_ids, {"search", "extract"})
        c.nonstop_evidence_ids = session.valid_ids(c.nonstop_evidence_ids, {"search", "extract"})
        if not c.duration_evidence_ids:
            c.estimated_max_flight_hours = None
        if not c.nonstop_evidence_ids:
            c.nonstop = None
        if (ctx.constraints.max_flight_hours is not None
                and c.estimated_max_flight_hours is not None
                and c.estimated_max_flight_hours > ctx.constraints.max_flight_hours):
            continue
        if ctx.constraints.direct_flights_only and c.nonstop is False:
            continue
        c.evidence_ids = list(dict.fromkeys(c.evidence_ids + c.duration_evidence_ids + c.nonstop_evidence_ids + c.drive_evidence_ids))
        accepted.append(c)
        if len(accepted) == limit:
            break
    report.candidates = accepted
    if len(accepted) < limit:
        report.limitations.append(f"Returned {len(accepted)} of {limit} requested candidates within the available research; unsuitable or duplicate options were not added.")
    # Discovery is rendered only from validated candidates, not an unchecked
    # parallel list of generic suggestions.
    report.findings = []
    return report


def _route_point_matches(name, actual):
    if not name or not actual:
        return False
    def names(value):
        # Allow a city plus country qualification and an explicitly given alias.
        value = normalize_text(value)
        return {part.strip() for part in re.split(r"[,()]", value) if part.strip()}
    # If both sides explicitly supply a different country qualifier, do not match.
    from trip_planner.services.country_names import exact_country_name
    def country(value):
        return next((normalize_country(part) for part in value.split(",")[1:]
                     if exact_country_name(part.strip())), None)
    if country(name) and country(actual) and country(name) != country(actual):
        return False
    return bool(names(name) & names(actual)) and (
        normalize_text(name).split(",")[0].strip() in names(actual)
        or normalize_text(actual).split(",")[0].strip() in names(name)
        or bool(names(name.split(",")[0]) & names(actual.split(",")[0])))


def _matching_map(session, ids, origin, destination, mode):
    modes = {TransportationMode.SELF_DRIVE: "DRIVE", TransportationMode.TAXI: "DRIVE",
             TransportationMode.PRIVATE_TRANSFER: "DRIVE", TransportationMode.RIDE_HAILING: "DRIVE",
             TransportationMode.WALKING: "WALK", TransportationMode.TRAIN: "TRANSIT",
             TransportationMode.BUS: "TRANSIT", TransportationMode.METRO: "TRANSIT",
             TransportationMode.TRAM: "TRANSIT"}
    expected = modes.get(mode)
    if not expected:
        return None
    for ref in ids:
        route = session.map_routes.get(ref, {})
        if (route.get("travel_mode") == expected
            and _route_point_matches(origin, route.get("origin"))
            and _route_point_matches(destination, route.get("destination"))
            and not any((route.get(key) or {}).get("partial_match")
                        for key in ("origin_match", "destination_match"))):
            return route
    return None


def validate_report(report: SpecialistReport, session: ResearchSession,
                    previous_ids: set[str] | None = None,
                    ctx: TripContext | None = None) -> SpecialistReport:
    """Check provenance for every populated structured field, not just prose."""
    previous_ids = previous_ids or set()

    def clean(ids):
        return list(dict.fromkeys(key for key in ids
                                  if key in session.evidence or key in previous_ids))

    def clean_items(items, limit):
        for item in items[:limit]:
            item.evidence_ids = clean(item.evidence_ids)
        return items[:limit]

    report.findings = clean_items(report.findings, 10)
    if isinstance(report, TransportationReport):
        report.primary_options = clean_items(report.primary_options, 3)
        for option in report.primary_options:
            option.cost_evidence_ids = session.valid_ids(option.cost_evidence_ids, {"search", "extract"})
            option.flight_duration_evidence_ids = session.valid_ids(option.flight_duration_evidence_ids, {"search", "extract"})
            option.nonstop_evidence_ids = session.valid_ids(option.nonstop_evidence_ids, {"search", "extract"})
            if not option.cost_evidence_ids:
                option.estimated_round_trip_group_cost = None
            if not option.flight_duration_evidence_ids:
                option.estimated_max_flight_segment_hours = None
                if option.mode == TransportationMode.FLIGHT:
                    option.estimated_outbound_hours = None
                    option.estimated_return_hours = None
            if not option.nonstop_evidence_ids:
                option.nonstop = None
            option.evidence_ids = clean(option.evidence_ids + option.cost_evidence_ids
                                        + option.flight_duration_evidence_ids + option.nonstop_evidence_ids)
        report.local_mobility_options = clean_items(report.local_mobility_options, 3)
        report.regional_journeys = clean_items(report.regional_journeys, 3)
        report.restrictions = clean_items(report.restrictions, 5)
        missing_map = False
        for journey in report.regional_journeys:
            route = _matching_map(session, journey.evidence_ids, journey.origin,
                                  journey.destination, journey.recommended_mode)
            if route:
                journey.estimated_distance_km = route["distance_meters"] / 1000 or None
                journey.estimated_duration_hours = route["duration_seconds"] / 3600 or None
            else:
                journey.evidence_ids = [key for key in journey.evidence_ids if key not in session.map_routes]
                journey.estimated_distance_km = None
                journey.estimated_duration_hours = None
                missing_map = True
        for option in report.primary_options:
            if option.mode in {TransportationMode.SELF_DRIVE, TransportationMode.PRIVATE_TRANSFER, TransportationMode.TAXI, TransportationMode.RIDE_HAILING, TransportationMode.WALKING}:
                route = _matching_map(session, option.evidence_ids, option.departure_hub,
                                      option.arrival_hub, option.mode)
                option.estimated_outbound_hours = (route["duration_seconds"] / 3600 or None) if route else None
                option.estimated_return_hours = None
                option.estimated_door_to_door_hours = None
                if not route:
                    missing_map = True
            elif option.mode == TransportationMode.FLIGHT and not option.flight_duration_evidence_ids:
                option.estimated_door_to_door_hours = None
        if missing_map:
            report.limitations.insert(0, "Some journey times and distances could not be verified. Check the route before setting off.")
        if not any(e.kind in ("search", "extract") for e in session.evidence.values()):
            report.limitations.insert(0, "No web evidence for current transport conditions, access or restrictions; verify before travel.")
        for restriction in report.restrictions:
            restriction.evidence_ids = session.valid_ids(restriction.evidence_ids, {"search", "extract"})

    elif isinstance(report, HotelResearchReport):
        report.hotels = clean_items(report.hotels, 3)
        for hotel in report.hotels:
            hotel.price_evidence_ids = session.valid_ids(hotel.price_evidence_ids, {"search", "extract"})
            if not hotel.price_evidence_ids or not hotel.price_basis:
                hotel.estimated_nightly_price = None
                hotel.price_basis = None
                hotel.price_evidence_ids = []
            if not hotel.evidence_ids:
                hotel.family_friendly = None
                hotel.parking_available = None
                hotel.vegetarian_breakfast = None
                hotel.amenities = []
            hotel.evidence_ids = clean(hotel.evidence_ids + hotel.price_evidence_ids)
        report.recommended_areas = clean_items(report.recommended_areas, 3)
    elif isinstance(report, VisaResearchReport):
        # Evidence must belong to the destination's reviewed authority.
        # Host/provenance checks do not prove semantic entailment or recency.
        country = ctx.destination_country if ctx else None
        if not country and ctx:
            from trip_planner.services.country_names import exact_country_name
            country = exact_country_name(ctx.destination)
        if not country and ctx is None:
            countries = {normalize_country(e.destination_country)
                         for e in report.entry_requirements}
            if len(countries) == 1:
                country = countries.pop()

        def extracted(items):
            for item in items:
                item.evidence_ids = [
                    key for key in session.valid_ids(item.evidence_ids, {"extract"})
                    if official_entry_source(session.evidence[key].url, country)
                ]
            return [item for item in items if item.evidence_ids]

        report.findings = extracted(report.findings)
        report.additional_documents = extracted(report.additional_documents[:10])
        report.entry_requirements = extracted([
            entry for entry in report.entry_requirements[:10]
            if country and normalize_country(entry.destination_country) == normalize_country(country)
        ])
        if not authority_domains(country):
            report.limitations.insert(0, "No reviewed destination authority is configured; consult the destination's official immigration or consular service.")
        # A positive/negative classification conflicting with its own conditions
        # is not a usable eligibility decision. Keep conditions as preliminary.
        for entry in report.entry_requirements:
            text = " ".join(entry.conditions).lower()
            exemption = bool(re.search(r"visa[ -]free|without a visa|visa exemption", text))
            condition = bool(re.search(r"\b(?:if|provided|only|hold(?:ers)?|subject to|valid)\b", text))
            if exemption and condition and entry.status in {"visa_required", "visa_free"}:
                # Only the explicit positive wording supports a conditional
                # classification; contrary/negative wording stays unresolved.
                entry.status = ("conditional_exemption"
                    if re.search(r"\b(?:can|may|eligible|allowed|permitted)\b", text)
                    and not re.search(r"\b(?:not|cannot|never|unless|without qualifying)\b", text)
                    else "unresolved")
            elif entry.status == "visa_required" and exemption:
                entry.status = "unresolved"
            elif entry.status == "visa_free" and re.search(r"\b(?:visa (?:is )?required|must obtain a visa)\b", text):
                entry.status = "unresolved"
        if session.stage == "chat_visa":
            def quotes_match(quotes, refs):
                texts = [" ".join(session.visa_extracts.get(ref, "").split()) for ref in refs]
                return bool(quotes) and all(
                    len(" ".join(q.split())) >= 20 and
                    any(" ".join(q.split()) in source for source in texts)
                    for q in quotes)
            if ctx and ctx.passport_nationalities:
                report.entry_requirements = [e for e in report.entry_requirements
                    if any(_mentioned(e.passport_nationality, nationality)
                           for nationality in ctx.passport_nationalities)]
            for entry in report.entry_requirements:
                # Conditions must be copied from the cited scope excerpts;
                # the model cannot add unsupported paraphrased conditions.
                condition_supported = all(
                    any(" ".join(c.split()) in " ".join(q.split()) for q in entry.rule_quotes)
                    for c in entry.conditions)
                if not quotes_match(entry.rule_quotes, entry.evidence_ids) or not condition_supported:
                    entry.status = "unresolved"
                    entry.conditions = []
                    entry.required_documents = []
                if (not quotes_match(entry.document_quotes, entry.evidence_ids)
                    or not all(any(" ".join(doc.split()) in " ".join(q.split())
                                   for q in entry.document_quotes) for doc in entry.required_documents)
                    or (entry.status in {"visa_free", "conditional_exemption"}
                        and any(re.search(r"\bvisa (?:application|requests?)\b|\bapply for (?:a )?visa\b",
                                          q, re.I) for q in entry.document_quotes))):
                    entry.required_documents = []
                if entry.status == "unresolved":
                    entry.conditions = []
                    entry.required_documents = []
                # Do not persist source text in conversation reports.
                entry.rule_quotes = []
                entry.document_quotes = []
            # Prevent unscoped facts or duplicate visa/application checklists
            # from bypassing the structured eligibility check.
            report.findings = []
            report.additional_documents = []
            report.limitations = ["Verify any remaining entry conditions and document requirements with the official authority before travel."]
        # Multiple conflicting statuses for the same traveller are unresolved.
        groups = {}
        for entry in report.entry_requirements:
            key = (normalize_text(entry.passport_nationality), normalize_country(entry.destination_country))
            groups.setdefault(key, []).append(entry)
        for entries in groups.values():
            if len({entry.status for entry in entries}) > 1:
                for entry in entries:
                    entry.status = "unresolved"
                    entry.conditions = []
                    entry.required_documents = []
        if not report.entry_requirements or all(e.status == "unresolved" for e in report.entry_requirements):
            report.limitations.insert(0, "No sufficiently clear official extracted source supports a definitive entry requirement; eligibility remains unresolved.")
    elif isinstance(report, ItineraryReport):
        for item in report.cost_items:
            item.evidence_ids = clean(item.evidence_ids)
        seen = set()
        days = []
        for day in sorted(report.days, key=lambda item: item.day):
            if day.day in seen or (ctx and ctx.duration_days and day.day > ctx.duration_days):
                continue
            seen.add(day.day)
            day.evidence_ids = clean(day.evidence_ids)
            days.append(day)
        report.days = days
    return report


def _money(value):
    return f"{value.currency} {value.amount}"


def _parts(*items):
    return " ".join(str(item) for item in items if item)


def _labeled(label, items):
    return f"{label}: {'; '.join(items)}." if items else ""


def report_findings(report: SpecialistReport) -> list[Finding]:
    """Project structured results into concise display/context items.
    The original typed report stays in state; this is not a second LLM call.
    """
    result = []

    def add(title, detail, refs):
        result.append(Finding(title=title, detail=detail, evidence_ids=refs))

    if isinstance(report, TransportationReport):
        for option in report.primary_options:
            cost = option.estimated_round_trip_group_cost
            add(f"{option.departure_hub} → {option.arrival_hub} ({option.mode.value})",
                _parts(option.description,
                       f"Outbound estimate: {option.estimated_outbound_hours:g}h." if option.estimated_outbound_hours else "",
                       f"Return estimate: {option.estimated_return_hours:g}h." if option.estimated_return_hours else "",
                       f"Longest flight segment estimate: {option.estimated_max_flight_segment_hours:g}h." if option.estimated_max_flight_segment_hours else "",
                       f"Door-to-door estimate: {option.estimated_door_to_door_hours:g}h." if option.estimated_door_to_door_hours else "",
                       "Nonstop indicated." if option.nonstop is True else "Connection indicated." if option.nonstop is False else "",
                       f"Indicative round-trip group cost: {_money(cost.minimum)}–{_money(cost.maximum)} ({cost.basis})." if cost else "",
                       f"Convenience: {option.convenience.value}.",
                       _labeled("Advantages", option.advantages),
                       _labeled("Trade-offs", option.disadvantages),
                       _labeled("Verify", option.verification_requirements)), option.evidence_ids)
        for option in report.local_mobility_options:
            add(option.mode.value.replace("_", " ").title(), _parts(option.description,
                f"Convenience: {option.convenience.value}.", _labeled("Advantages", option.advantages),
                _labeled("Trade-offs", option.disadvantages)), option.evidence_ids)
        for journey in report.regional_journeys:
            add(f"{journey.origin} → {journey.destination}",
                _parts(f"Suggested mode: {journey.recommended_mode.value.replace("_", " ")}.",
                       f"Estimated distance: {journey.estimated_distance_km:g} km." if journey.estimated_distance_km is not None else "",
                       f"Estimated duration: {journey.estimated_duration_hours:.1f}h." if journey.estimated_duration_hours is not None else "",
                       _labeled("Considerations", journey.considerations)), journey.evidence_ids)
        result.extend(report.restrictions)
    elif isinstance(report, HotelResearchReport):
        for hotel in report.hotels:
            facts = [f"{label}: {'indicated' if value else 'not indicated'}."
                     for label, value in (("Family-friendly", hotel.family_friendly),
                                          ("Parking", hotel.parking_available),
                                          ("Vegetarian breakfast", hotel.vegetarian_breakfast))
                     if value is not None]
            add(f"{hotel.name} — {hotel.location}",
                _parts(hotel.rationale, *facts, _labeled("Amenities", hotel.amenities),
                       f"Indicative nightly price: {_money(hotel.estimated_nightly_price)} ({hotel.price_basis}); availability unconfirmed." if hotel.estimated_nightly_price else "",
                       _labeled("Limitations", hotel.limitations)), hotel.evidence_ids)
        result.extend(report.recommended_areas)
    elif isinstance(report, VisaResearchReport):
        for entry in report.entry_requirements:
            add(f"{entry.passport_nationality} passport — {entry.destination_country}",
                _parts(f"Preliminary status: {entry.status.replace('_', ' ')}.",
                       f"Residence considered: {entry.residence_country}." if entry.residence_country else "",
                       _labeled("Conditions", entry.conditions),
                       _labeled("Documents", entry.required_documents)), entry.evidence_ids)
        result.extend(report.additional_documents)
    elif isinstance(report, ItineraryReport):
        for day in report.days:
            add(f"Day {day.day}: {day.title}",
                _parts(_labeled("Activities", day.activities), day.transport_notes,
                       _labeled("Considerations", day.considerations)) or "Proposed day plan.",
                day.evidence_ids)
    result.extend(report.findings)
    return result


def retained_hotel_names(state: ConversationState) -> list[str]:
    report = state.reports.get("hotel")
    return [h.name for h in report.hotels[:3]] if isinstance(report, HotelResearchReport) else []


def scoped_research_report(report, scope, names=()):
    """Validate the scoped output boundary; do not silently accept substitutions."""
    if scope == "hotel_compare":
        if not isinstance(report, HotelResearchReport):
            raise ValueError("Expected hotel comparison")
        allowed = {normalize_text(n) for n in names}
        if not allowed or report.recommended_areas or any(
                normalize_text(h.name) not in allowed for h in report.hotels):
            raise ValueError("Comparison introduced a different shortlist")
        # Compact rendering normally hides findings when hotels are populated.
        # Keep the decision first and render any returned matching hotel facts.
        findings = list(report.findings)
        if report.hotels:
            findings += report_findings(report.model_copy(update={"findings": []}))
        limits = list(report.limitations) + [
            "Compare like-for-like room rates and inclusions; current prices and availability are not confirmed."]
        return report.model_copy(update={"hotels": [], "findings": findings[:10], "limitations": limits})
    if scope == "activities_only":
        if not isinstance(report, ItineraryReport):
            raise ValueError("Expected activities report")
        if report.days:
            raise ValueError("Activities-only request returned a day plan")
        return report.model_copy(update={"cost_items": []})
    if scope == "budget_estimate":
        if not isinstance(report, ItineraryReport):
            raise ValueError("Expected budget estimate")
        return report.model_copy(update={"days": [], "limitations": list(report.limitations) + [
            "Budget figures are estimates, not confirmed booking prices; actual costs may vary."]})
    return report


def supporting_findings(state: ConversationState, action: Capability, *, research_scope="") -> list[Finding]:
    # Budget-aware hotel searches may use the compatible retained itinerary
    # allowance, without importing unrelated specialist reports.
    if action == Capability.HOTEL:
        from trip_planner.services.budget import hotel_search_budget_finding, retained_cost_items
        allowance = hotel_search_budget_finding(state.context, retained_cost_items(state))
    else:
        allowance = None
    if research_scope == "hotel_compare" and action == Capability.HOTEL:
        hotel = state.reports.get("hotel")
        if not isinstance(hotel, HotelResearchReport):
            return []
        return [Finding(title=f.title, detail=(DATE_REFERENCE + " " if DATE_REFERENCE in hotel.limitations else "") + f.detail[:650],
                        evidence_ids=f.evidence_ids[:4]) for f in report_findings(hotel)[:6]] + ([allowance] if allowance else [])
    if action != Capability.ITINERARY:
        return [allowance] if allowance else []
    if research_scope == "activities_only":
        report = state.reports.get("itinerary")
        if not isinstance(report, ItineraryReport):
            return []
        return [Finding(title=f"Previously planned day {day.day}: {day.title}",
                       detail="; ".join(day.activities)[:650] or "No activities recorded.",
                       evidence_ids=day.evidence_ids[:4]) for day in report.days[:5]]
    findings = []
    keys = ("transport", "hotel") if research_scope == "budget_estimate" else ("transport", "hotel", "visa")
    for key in keys:
        report = state.reports.get(key)
        if report:
            items = report_findings(report)
            if isinstance(report, TransportationReport):
                # Retain the requested excursion before generic transport findings.
                journeys = {f"{j.origin} → {j.destination}" for j in report.regional_journeys}
                items = ([item for item in items if item.title in journeys]
                         + report.restrictions[:2]
                         + [item for item in items if item.title not in journeys and item not in report.restrictions])
            for item in items[:4]:
                detail = item.detail
                if DATE_REFERENCE in report.limitations:
                    detail = DATE_REFERENCE + " " + detail
                findings.append(Finding(title=item.title, detail=detail[:650],
                                        evidence_ids=item.evidence_ids[:4]))
    return findings


def render_discovery(report: DiscoveryReport, ctx: TripContext, *, comparison=False) -> str:
    lines = ["Destination options are provisional. Availability, total trip cost and source applicability are not confirmed."]
    def missing(c):
        return (bool(ctx.notes) or not c.evidence_ids
                or (ctx.travel_scope is not None and not ctx.origin_country)
                or (ctx.max_drive_hours is not None and c.estimated_drive_hours is None)
                or (ctx.constraints.max_flight_hours is not None and c.estimated_max_flight_hours is None)
                or (ctx.constraints.direct_flights_only and c.nonstop is not True))
    if comparison and len(report.candidates) > 1:
        best = report.candidates[0]
        lines.append(f"**Best provisional fit among the returned options: {best.city_or_region}, {best.country}.**")
    last_group = None
    # Preserve the same ordering as the retained shortlist for ordinal follow-ups.
    for c in report.candidates:
        group = missing(c)
        if group != last_group:
            lines.append("\n**Additional possibilities — mandatory constraints unverified**" if group else
                         "\n**Options with retrieved related sources — applicability still to verify**")
            last_group = group
        flight_unknown = ((ctx.constraints.max_flight_hours is not None and c.estimated_max_flight_hours is None)
                          or (ctx.constraints.direct_flights_only and c.nonstop is None))
        # Keep the experiential rationale, but do not repeat an unsupported
        # transport claim from free text when connectivity is unknown.
        duration_unknown = ctx.max_drive_hours is not None and c.estimated_drive_hours is None
        rationale = c.rationale
        if (flight_unknown or duration_unknown) and re.search(
                r"\b(?:flight|fly|nonstop|direct|driv\w*|road|hours?|hrs?|minutes?|mins?)\b", rationale, re.I):
            rationale = "The required journey connectivity or duration has not been established."
        if comparison and c.comparison_rationale:
            rationale += " " + c.comparison_rationale if not (flight_unknown or duration_unknown) else (
                " " + c.comparison_rationale if not re.search(
                    r"\b(?:flight|fly|nonstop|direct|driv\w*|road|hours?|hrs?|minutes?|mins?)\b",
                    c.comparison_rationale, re.I) else "")
        parts = [rationale, _labeled("Experiences", c.relevant_experiences),
                 _labeled("To verify", c.feasibility_questions)]
        if c.estimated_drive_hours is not None:
            parts.append(f"Source-reported one-way drive estimate: {c.estimated_drive_hours:g}h (not live traffic).")
        elif duration_unknown:
            parts.append("The requested driving limit is unverified.")
        if c.estimated_max_flight_hours is not None:
            parts.append(f"Source-reported maximum flight duration (check both directions): {c.estimated_max_flight_hours:g}h.")
        if c.nonstop is not None:
            parts.append("Nonstop route indicated." if c.nonstop else "Connection indicated.")
        if missing(c):
            parts.append("Some mandatory constraints remain unverified; this is a possible candidate, not a confirmed match.")
        refs = ", ".join(c.evidence_ids)
        lines.append(f"- **{c.city_or_region}, {c.country}** — {' '.join(parts)}" +
                     (f" [Evidence: {refs}]" if refs else " [No retrieved evidence]"))
    if not report.candidates:
        lines = ["I couldn't identify suitable candidates within the current research limits."]
    lines.extend(f"- Limitation: {s}" for s in report.limitations[:3])
    return "\n".join(lines)


def render_report(action: Capability, report: SpecialistReport) -> str:
    title = {"transport": "Transportation", "hotel": "Accommodation",
             "visa": "Entry requirements", "itinerary": "Suggested itinerary"}[action.value]
    lines = [f"**{title}**"]
    if action == Capability.TRANSPORT:
        lines.append("Route times and driving restrictions are preliminary; check the operator and official road/traffic authority before travel.")
    if action == Capability.ITINERARY:
        lines.append("Proposed schedule; verify operating hours, access and travel conditions for your dates.")
    if action == Capability.VISA:
        lines.append("Preliminary guidance only; confirm current rules with the relevant official authority before travel.")
    findings = report_findings(report)
    if isinstance(report, HotelResearchReport) and report.hotels:
        # Named properties answer a hotel shortlist; avoid unrelated area dumps.
        findings = findings[:len(report.hotels)]
    if isinstance(report, TransportationReport) and report.regional_journeys:
        # Put the actual road journey first.
        names = {f"{j.origin} → {j.destination}" for j in report.regional_journeys}
        findings = sorted(findings, key=lambda item: item.title not in names)
    for item in findings:
        refs = ", ".join(item.evidence_ids)
        tag = f" [Related sources: {refs}]" if refs else " [Unverified suggestion]"
        detail = item.detail
        if action == Capability.TRANSPORT and item.evidence_ids:
            # Related sources do not prove each assertion in free text.
            tag = f" [Related sources: {refs}; estimates/conditions require verification]"
        if isinstance(report, TransportationReport):
            for marker in ("Considerations: ", "Trade-offs: ", "Verify: "):
                detail = detail.replace(" " + marker, "\n\n" + marker)
        if isinstance(report, ItineraryReport):
            detail = detail.replace("Activities: ", "").replace(".;", ";").replace("..", ".")
            detail = detail.replace("; ", "\n- ")
        lines.append(f"**{item.title}**\n{detail}{tag}")
    if not findings:
        lines.append("No usable findings were returned within the research limits.")
    lines.extend(f"- {s}" for s in report.limitations[:3])
    return "\n\n".join(lines)


def render_direct_reply(reply: str, question: str | None) -> str:
    """Do not append the same question twice when the router includes it in reply."""
    lines = [reply.strip()] if reply and reply.strip() else []
    if question and normalize_text(question).rstrip("?.! ") not in normalize_text(reply).rstrip("?.! "):
        lines.append(question)
    return "\n\n".join(lines) or "How can I help with your trip?"