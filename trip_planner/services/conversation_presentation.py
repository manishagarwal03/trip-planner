"""Render validated conversational research without a second model call.

Keep generated reports and evidence identifiers untouched in memory.
Only presentation is shortened. Live-provider results use their existing
display/attribution path, not this web-only presentation module.
"""
from urllib.parse import urlsplit
import re

from trip_planner.models.conversation import Capability
from trip_planner.models.discovery import DiscoveryReport
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.models.plan import ItineraryReport
from trip_planner.models.transportation import TransportationReport
from trip_planner.services.candidate_validation import normalize_country, normalize_text
from trip_planner.services.conversation_policy import excluded_keys, compatible_discovery_candidates
from trip_planner.services.conversation import report_findings


def candidate_summaries(candidates):
    """Bounded generated facts for the existing Concierge, not raw web evidence."""
    return [{
        "name": f"{c.city_or_region}, {c.country}",
        "rationale": c.rationale[:350],
        "experiences": [x[:100] for x in c.relevant_experiences[:3]],
        "max_flight_hours_estimate": c.estimated_max_flight_hours,
        "nonstop_indicated": c.nonstop,
        "drive_hours_estimate": c.estimated_drive_hours,
        "related_sources_retrieved": bool(c.evidence_ids),
    } for c in candidates[:5]]


class SourceFootnotes:
    """Number relevant web citations in display order; never display internal IDs."""

    def __init__(self):
        self._refs = {}
        self._sources = {}
        self._places = {}

    def add_evidence(self, evidence):
        for item in evidence:
            if item.kind not in {"search", "extract"} or not item.url:
                continue
            try:
                url = urlsplit(item.url)
                if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
                    continue
            except ValueError:
                continue
            self._sources[item.evidence_id] = item

    def cite(self, ids):
        numbers = []
        for eid in ids:
            if eid not in self._sources:
                continue
            item = self._sources[eid]
            # Same URL may be retrieved for multiple tasks.
            if item.url not in self._refs:
                self._refs[item.url] = (len(self._refs) + 1, item)
            numbers.append(self._refs[item.url][0])
        return " " + " ".join(f"[{i}]" for i in dict.fromkeys(numbers)) if numbers else " (unverified)"

    def associate_place(self, kind, name, location, ids, *, single=False):
        """Bind only explicit typed public places to their own evidence.
        This turn-local metadata never enters the report or model context.
        Conflicting associations fail closed instead of choosing a location.
        """
        key = (kind, name)
        record = (location, tuple(dict.fromkeys(ids)), single)
        if key not in self._places:
            self._places[key] = record
        elif self._places[key] != record:
            self._places[key] = None

    def place_records(self):
        return {k: v for k, v in self._places.items() if v is not None}

    def related_place_sources(self, ids):
        # Only URLs actually cited in the displayed section, not the entire
        # evidence ledger or provider responses.
        return [self._sources[eid].url for eid in ids
                if eid in self._sources and self._sources[eid].url in self._refs]

    def source_items(self):
        """Related web research for this draft, not assertion-level attribution."""
        return [{"title": " ".join((item.title or urlsplit(item.url).hostname or "Source").split())[:120],
                 "url": item.url} for _, item in self._refs.values()]

    def footer(self, used_ids=None):
        refs = [(number, item) for number, item in self._refs.values()
                if used_ids is None or number in used_ids]
        if not refs:
            return ""
        lines = ["**Sources** (related information; applicability still needs verification)"]
        for number, item in refs:
            title = " ".join((item.title or urlsplit(item.url).hostname or "Source").split())[:120]
            # The UI already handles plain HTTPS links, including escaping.
            lines.append(f"- [{number}] {title} — {item.url}")
        return "\n".join(lines)


def _limits(items):
    """Do not truncate safety conditions or remove unknowns; de-duplicate."""
    return "\n".join("- " + text.strip() for text in dict.fromkeys(items) if text.strip())


def _candidate_gaps(c, ctx):
    gaps = []
    if not c.evidence_ids:
        gaps.append("reliable supporting sources")
    if ctx.constraints.max_flight_hours is not None and c.estimated_max_flight_hours is None:
        gaps.append("flight duration in both directions")
    if ctx.constraints.direct_flights_only and c.nonstop is not True:
        gaps.append("nonstop connectivity")
    if ctx.max_drive_hours is not None and c.estimated_drive_hours is None:
        gaps.append("driving duration")
    if ctx.travel_scope and not ctx.origin_country:
        gaps.append(f"whether the trip meets your {ctx.travel_scope} requirement")
    if ctx.notes:
        gaps.append("additional stated requirements")
    return gaps


def _candidate_detail(c, ctx, footnotes, *, recommendation=False, comparison=False):
    gaps = _candidate_gaps(c, ctx)
    transport_uncertain = any(x in gaps for x in ("flight duration in both directions", "nonstop connectivity",
                                                   "driving duration"))
    reason = c.rationale
    if transport_uncertain and re.search(r"\b(?:flight|fly|nonstop|direct|driv\w*|road|hours?|hrs?|minutes?|mins?)\b", reason, re.I):
        # Keep the same conservative rationale filtering as legacy presentation.
        reason = ""
    experiences = "; ".join(c.relevant_experiences[:3])
    lines = [reason] if reason else []
    if comparison and c.comparison_rationale and not (transport_uncertain and re.search(r"\b(?:flight|fly|nonstop|direct|driv\w*|road|hours?|hrs?|minutes?|mins?)\b", c.comparison_rationale, re.I)):
        lines.append(c.comparison_rationale)
    if experiences:
        lines.append("Highlights: " + experiences + ".")
    if c.nonstop is True:
        lines.append("Nonstop route reported, not confirmed.")
    if c.estimated_max_flight_hours is not None:
        lines.append(f"Estimated maximum flight duration (source estimate): {c.estimated_max_flight_hours:g}h (check both directions).")
    if c.estimated_drive_hours is not None:
        lines.append(f"Estimated drive (source estimate): {c.estimated_drive_hours:g}h (not live traffic).")
    if gaps:
        lines.append("Still to verify: " + ", ".join(gaps) + ".")
    if c.feasibility_questions:
        lines.append("Checks: " + "; ".join(c.feasibility_questions) + ".")
    return " ".join(lines) + footnotes.cite(c.evidence_ids + c.duration_evidence_ids
                                         + c.nonstop_evidence_ids + c.drive_evidence_ids)


def compact_discovery(report, ctx, footnotes, *, comparison=False, recommendation=False):
    candidates = report.candidates[:1] if recommendation else report.candidates
    if not candidates:
        return "I couldn't identify a suitable option within the current research limits." + (
            "\n\n" + _limits(report.limitations) if report.limitations else "")
    lines = []
    for c in candidates:
        footnotes.associate_place("destinations", f"{c.city_or_region}, {c.country}", "",
                                 c.evidence_ids, single=len(candidates) == 1)
    if recommendation:
        lines.append(f"**My provisional recommendation: {candidates[0].city_or_region}, {candidates[0].country}.**")
        lines.append(_candidate_detail(candidates[0], ctx, footnotes, recommendation=True))
    else:
        if comparison and len(candidates) > 1:
            lines.append(f"**Best provisional fit: {candidates[0].city_or_region}, {candidates[0].country}.**")
        for i, c in enumerate(candidates, 1):
            lines.append(f"**{i}. {c.city_or_region}, {c.country}**\n" + _candidate_detail(c, ctx, footnotes, comparison=comparison))
    lines.append("These are provisional options; exact availability and total trip cost are not confirmed."
                 if not recommendation else "This is a preference-based recommendation, not a confirmed match to every constraint. Availability and total cost still need checking.")
    if report.limitations:
        lines.append(_limits(report.limitations))
    return "\n\n".join(lines)


def flight_only_question(message):
    return bool(re.search(r"\b(?:flights?|airfares?|airlines?)\b", message, re.I)
                and not re.search(r"\b(?:rent(?:al|ing)?|road|driv\w*|transfer|taxi|metro|hotel|visa|itinerary|getting around)\b", message, re.I))


def scoped_transport_report(report, message):
    """Display projection only; the complete validated report stays in state."""
    if not isinstance(report, TransportationReport) or not flight_only_question(message):
        return report
    def relevant(text):
        return bool(re.search(r"\b(?:flight|flights|airfare|airfares|airline|airlines|fare|fares|nonstop|non-stop|airport|baggage|seat availability|timetable|schedule)\b", text, re.I)
                    and not re.search(r"\b(?:road|driving|rental|visa|entry|hotel|local transport|taxi|mountain)\b", text, re.I))
    return report.model_copy(update={
        "primary_options": [x for x in report.primary_options if x.mode.value == "flight"],
        "local_mobility_options": [], "regional_journeys": [], "restrictions": [
            f for f in report.restrictions if relevant(f.title)],
        "findings": [f for f in report.findings if relevant(f.title)],
        "limitations": [v for v in report.limitations if not re.search(
            r"\b(?:road|driving|rental|maps|mapping|mountain|visa|hotel)\b", v, re.I)]
    })


def hotel_status_fields(ctx, message):
    """Display only amenity status fields relevant to this request.

    The typed hotel report remains unchanged. Positive or negative factual
    limitations in rationale/amenities/limitations are not removed.
    """
    if ctx is None:
        return {"Family-friendly", "Parking", "Vegetarian breakfast"}
    interests = " ".join([message, *ctx.accommodation_preferences]).casefold()
    fields = set()
    if (ctx.preferences.travel_style == "family"
            or (ctx.travellers and (ctx.travellers.children_count or ctx.travellers.children_ages))
            or re.search(r"\b(?:famil(?:y|ies)|children|child|kids?)\b", interests)):
        fields.add("Family-friendly")
    if (re.search(r"\b(?:parking|park a car|rental car|self.driv\w*|car rental)\b", interests)
            or any(re.search(r"\b(?:parking|rental car|self.driv\w*|car rental)\b", p, re.I)
                   for p in ctx.mobility_preferences)):
        fields.add("Parking")
    if (re.search(r"\b(?:vegetarian|vegan|plant.based)\b", interests)
            or any(re.search(r"\b(?:vegetarian|vegan|plant.based)\b", p, re.I)
                   for p in ctx.preferences.dietary_preferences)):
        fields.add("Vegetarian breakfast")
    return fields


def compact_report(action, report, footnotes, *, flight_only=False, context=None, message=""):
    """Render task-specific data; no extra summarizer or evidence revalidation."""
    titles = {"transport": "Getting around", "hotel": "Where to stay",
              "visa": "Visa and entry", "itinerary": "Suggested itinerary"}
    lines = [f"**{'Flights' if action == Capability.TRANSPORT and flight_only else titles[action.value]}**"]
    if isinstance(report, ItineraryReport):
        # Show the material mismatch adjacent to the plan/cost section rather
        # than bury it in the trailing general limitations.
        from trip_planner.services.budget import _ACCOMMODATION_NOTE
        lines.extend(x for x in report.limitations if x.startswith(_ACCOMMODATION_NOTE))
    if isinstance(report, HotelResearchReport) and report.hotels:
        from trip_planner.services.budget import HOTEL_BUDGET_NOTES
        for note in report.limitations:
            if note.startswith(HOTEL_BUDGET_NOTES):
                lines.append(note)
        for h in report.hotels:
            footnotes.associate_place("hotels", h.name, h.location, h.evidence_ids + h.price_evidence_ids,
                                     single=len(report.hotels) == 1)
            def status(v):
                return "indicated" if v is True else "not indicated" if v is False else "not verified"
            selected = hotel_status_fields(context, message)
            facts = " · ".join(f"{label}: {status(value)}" for label, value in (
                ("Family-friendly", h.family_friendly), ("Parking", h.parking_available),
                ("Vegetarian breakfast", h.vegetarian_breakfast)) if label in selected)
            details = [h.rationale]
            if facts:
                details.append(facts + ".")
            if h.amenities:
                details.append("Other relevant amenities: " + "; ".join(h.amenities) + ".")
            if h.estimated_nightly_price is not None and h.price_basis and context and context.constraints.total_budget:
                from trip_planner.services.budget import hotel_budget_findings
                details.append(hotel_budget_findings([h], context)[0].detail)
            elif h.estimated_nightly_price is not None and h.price_basis:
                details.append(f"Indicative nightly price: {h.estimated_nightly_price.currency} {h.estimated_nightly_price.amount} ({h.price_basis}); availability unconfirmed.")
            if h.limitations:
                details.append(" ".join(h.limitations))
            lines.append(f"**{h.name}** — {h.location}\n" + "\n".join(details) + footnotes.cite(h.evidence_ids + h.price_evidence_ids))
        if context is not None and re.search(r"\bbreakfast\b", " ".join(
                [message, *context.accommodation_preferences]), re.I):
            lines.append("Check whether breakfast is included in your room rate.")
        lines.append("Confirm amenities and room availability for your dates before booking.")
    elif isinstance(report, ItineraryReport) and report.days:
        lines.append("Provisional plan; confirm opening hours and travel conditions. Keep arrival and departure activities flexible until travel timings are confirmed.")
        for day in report.days:
            activities = "\n".join("- " + a for a in day.activities)
            detail = [activities, ("Travel: " + day.transport_notes) if day.transport_notes else "",
                      ("Keep in mind: " + " ".join(day.considerations)) if day.considerations else ""]
            lines.append(f"**Day {day.day}: {day.title}**\n" + "\n".join(x for x in detail if x) + footnotes.cite(day.evidence_ids))
        # Preserve material findings, including missing research and evidence;
        # task is instructed not to duplicate the schedule in these fields.
        for f in report.findings:
            lines.append(f"**{f.title}** — {f.detail}" + footnotes.cite(f.evidence_ids))
    else:
        if action == Capability.VISA:
            lines.append("Preliminary guidance; confirm current entry conditions with the official authority before travel.")
        if action == Capability.TRANSPORT and not flight_only:
            lines.append("Route estimates and rental restrictions are provisional; check the operator and official road conditions before travel.")
        findings = report_findings(report)
        if isinstance(report, TransportationReport) and report.regional_journeys:
            names = {f"{j.origin} → {j.destination}" for j in report.regional_journeys}
            findings = sorted(findings, key=lambda f: f.title not in names)
        for f in findings:
            lines.append(f"**{f.title}** — {f.detail}" + footnotes.cite(f.evidence_ids))
        if not findings:
            lines.append("I couldn’t confirm enough information to give you a reliable answer.")
    if report.limitations:
        remaining = [x for x in report.limitations if x not in lines]
        if remaining:
            lines.append(_limits(remaining))
    return "\n\n".join(lines)


def retained_hotel_transport_fallback(report, context, message):
    """Focused local rendering, only for an explicit transit comparison.

    It is not a ranker and does not change the retained report, route decision,
    source set or synthesis payload. All recorded hotel limitations remain.
    """
    transit = re.compile(
        r"\b(?:public transport(?:ation)?|transit|metro|subway|tram|rail|train|bus|station)s?\b",
        re.I)
    compare = re.compile(r"\b(?:which|compare|comparison|best|most convenient|closest|nearest)\b", re.I)
    other = re.compile(r"\b(?:price|cost|budget|cheapest|breakfast|parking|pool|room|availability|airport transfer)s?\b", re.I)
    if (not isinstance(report, HotelResearchReport) or not report.hotels
            or not transit.search(message) or not compare.search(message)
            or other.search(message)):
        return None
    lines = ["Here is the earlier research, not a fresh lookup.",
             "For public transport, these are the recorded location and access details. "
             "I cannot establish a verified ranking from these notes alone."]
    selected = hotel_status_fields(context, message)
    for hotel in report.hotels:
        # Retain the full rationale, including any negative qualifications.
        details = [hotel.rationale]
        transport_amenities = [a for a in hotel.amenities if transit.search(a)]
        details.extend(transport_amenities)
        # Retain restrictions recorded as amenities, not just in limitations.
        details.extend(a for a in hotel.amenities if re.search(
            r"\b(?:no|not|only|limited|unavailable|unverified|restricted|requires?|extra|fee|charge|subject to)\b",
            a, re.I))
        if not transit.search(" ".join([hotel.location, hotel.rationale, *transport_amenities, *hotel.limitations])):
            details.append("No specific public-transport access was recorded.")
        facts = " · ".join(
            f"{label}: {'indicated' if value is True else 'not indicated' if value is False else 'not verified'}"
            for label, value in (("Family-friendly", hotel.family_friendly),
                                 ("Parking", hotel.parking_available),
                                 ("Vegetarian breakfast", hotel.vegetarian_breakfast))
            if label in selected)
        if facts:
            details.append(facts + ".")
        details.extend(hotel.limitations)
        lines.append(f"**{hotel.name}** — {hotel.location}\n" + " ".join(dict.fromkeys(details)))
    if context is not None and re.search(r"\bbreakfast\b", " ".join(context.accommodation_preferences), re.I):
        lines.append("Check whether breakfast is included in your room rate.")
    lines.append("Confirm amenities and room availability for your dates before booking.")
    if report.limitations:
        lines.append(_limits(report.limitations))
    return "\n\n".join(lines)


def missing_itinerary_places(report, places, *, require_days=False):
    """Require named requested places in actual day content, not in caveats."""
    if not isinstance(report, ItineraryReport):
        return []
    if not report.days:
        return list(places) if require_days else []
    text = " ".join(" ".join([day.title, *day.activities, day.transport_notes or ""])
                    for day in report.days).casefold()
    return [p for p in places if not re.search(r"(?<!\w)" + re.escape(p.casefold()) + r"(?!\w)", text)]


def protect_itinerary_budget(report, context):
    """No invented price allocations. Disclose the budget and missing confirmation."""
    if not isinstance(report, ItineraryReport) or not report.days or not context.constraints.total_budget:
        return report
    budget = context.constraints.total_budget
    note = (f"Your total budget is {budget.currency} {budget.amount:,}. "
            "Confirm the combined cost of transport, accommodation, meals and activities "
            "before deciding whether this plan fits your budget.")
    return report.model_copy(update={"limitations": list(dict.fromkeys([*report.limitations, note]))})


def shareable_itinerary(report, ctx, footnotes):
    """Share-ready view of the stored plan, with reconciled total and caveats."""
    from trip_planner.services.budget import normalize_itinerary_costs, cost_findings
    normalized = normalize_itinerary_costs(report, ctx)
    route = " → ".join(x for x in (ctx.origin, ctx.destination) if x)
    facts = [route, f"{ctx.duration_days} days" if ctx.duration_days else "",
             f"{ctx.party_size} travellers" if ctx.party_size else ""]
    if ctx.travellers:
        if ctx.travellers.adults is not None:
            facts.append(f"{ctx.travellers.adults} adult" + ("s" if ctx.travellers.adults != 1 else ""))
        if ctx.travellers.children_count is not None:
            facts.append(f"{ctx.travellers.children_count} " + ("child" if ctx.travellers.children_count == 1 else "children"))
    if ctx.start_date and ctx.return_date:
        facts.append(f"{ctx.start_date.isoformat()} to {ctx.return_date.isoformat()}")
    if ctx.mobility_preferences:
        facts.append(", ".join(ctx.mobility_preferences))
    if ctx.preferences.dietary_preferences:
        facts.append(", ".join(ctx.preferences.dietary_preferences))
    lines = ["**Trip at a glance**", " · ".join(x for x in facts if x) or "Saved trip details"]
    budget = ctx.constraints.total_budget
    if budget:
        lines.append(f"**Trip budget:** {budget.currency} {budget.amount:,}")
    cost_rows = cost_findings(report.cost_items, ctx)
    if report.cost_items or budget:
        total = cost_rows[-1]
        lines.append(f"**{total.title}:** {total.detail}" + footnotes.cite(
            [eid for item in report.cost_items for eid in item.evidence_ids]))
    from trip_planner.services.budget import _ACCOMMODATION_NOTE
    lines.extend(x for x in normalized.limitations if x.startswith(_ACCOMMODATION_NOTE))
    lines.append("**Suggested itinerary**")
    if ctx.duration_days and {d.day for d in report.days} != set(range(1, ctx.duration_days + 1)):
        lines.append("The saved itinerary is incomplete; only the recorded days are shown.")
    for day in normalized.days:
        parts = ["\n".join("- " + a for a in day.activities),
                 "Travel: " + day.transport_notes if day.transport_notes else "",
                 "Keep in mind: " + " ".join(day.considerations) if day.considerations else ""]
        detail = "\n".join(x for x in parts if x) or "No detailed activities recorded."
        lines.append(f"**Day {day.day}: {day.title}**\n" + detail + footnotes.cite(day.evidence_ids))
    # All non-cost findings and limitations survive; don't copy duplicate
    # category details or replace actual constraints with a generic warning.
    cost_titles = {f.title for f in cost_rows}
    for f in normalized.findings:
        if f.title not in cost_titles:
            lines.append(f"**{f.title}** — {f.detail}" + footnotes.cite(f.evidence_ids))
    lines.extend(x for x in normalized.limitations if not x.startswith(_ACCOMMODATION_NOTE))
    lines.append("**Bottom line:** This is your saved plan, not a fresh check of current information or a booking confirmation. Confirm opening hours, route conditions, availability and costs before committing.")
    return "\n\n".join(lines)


def retained_response(proposal, state, prior_context, routing, footnotes, *, message=""):
    """Return (reply, reused) or None for the ordinary research path.

    The model chooses the outcome; policy checks the exact retained objects.
    Never authorize a fresh or paid lookup from a missing/ambiguous reuse request.
    """
    view = getattr(proposal, "retained_view", "")
    if not view:
        return None
    if any(e.kind not in {"search", "extract"} for e in state.evidence):
        return ("I don't have compatible web-generated research to reuse for that request.", False)
    if (state.context != prior_context or routing.get("applied_fields")
            or routing.get("rejected_updates") or routing.get("context_extraction_failed")
            or routing.get("context_advisory_transport") or routing.get("resumed_actions")
            or state.pending_actions):
        return ("Trip details have changed or remain unresolved. I need updated research before relying on the previous results.", False)
    actions = getattr(proposal, "actions", [])
    if len(actions) != 1:
        return ("I couldn't identify which earlier research to use.", False)
    action = actions[0]
    if view in {"recommend_one", "compare"} and action == Capability.DISCOVERY:
        ctx = state.context
        candidates = compatible_discovery_candidates(state)
        if view == "recommend_one":
            choice = normalize_text(getattr(proposal, "selected_candidate", ""))
            matches = [c for c in candidates if normalize_text(f"{c.city_or_region}, {c.country}") == choice]
            if len(matches) != 1:
                return ("I couldn't identify one supported choice from the retained shortlist. Would you like me to refresh the shortlist?", False)
            candidates = matches
        if not candidates:
            return ("There is no compatible retained shortlist. Would you like me to research destinations?", False)
        text = compact_discovery(DiscoveryReport(candidates=candidates), ctx, footnotes,
                                 recommendation=view == "recommend_one")
        return (text, True)
    if view in {"hotel_pick", "hotel_activities"} and action == Capability.HOTEL:
        from trip_planner.services.contextual_followup import (
            BEST_VALUE, web_hotel_report, matched_hotel, value_reply, selected_hotel_reply,
            hotel_activities_reply, hotel_eligible)
        from trip_planner.services.budget import retained_cost_items
        cost_items = retained_cost_items(state)
        report = web_hotel_report(state)
        if report is None:
            return ("I don't have compatible retained resort information.", False)
        if view == "hotel_pick" and (BEST_VALUE.fullmatch(message) or
                re.search(r"\b(?:value for money|best value|cheapest)\b", message, re.I)):
            from trip_planner.services.conversation import DATE_REFERENCE
            if DATE_REFERENCE in report.limitations:
                return ("The previous rates are not applicable to your new dates. Comparable quotes are needed.", False)
            text, _ = value_reply(report.hotels, state.context, footnotes,
                valid_ids={e.evidence_id for e in state.evidence if e.kind in {"search", "extract"}},
                cost_items=cost_items)
            return text, True
        hotel = matched_hotel(state, getattr(proposal, "selected_candidate", ""))
        if hotel is None:
            return ("Which of the retained resorts do you mean?", False)
        if view == "hotel_activities":
            return hotel_activities_reply(hotel, footnotes), True
        if not hotel_eligible(hotel, state.context, cost_items):
            return ("That retained option conflicts with a known trip requirement or the budget. I cannot recommend it without new comparable information.", False)
        return selected_hotel_reply(hotel, state.context, footnotes, cost_items), True
    if view == "budget_recap" and action == Capability.ITINERARY:
        from trip_planner.services.budget import assess_costs, normalize_itinerary_costs, reconcile_itinerary_accommodation
        from trip_planner.services.conversation import DATE_REFERENCE
        from trip_planner.services.contextual_followup import retained_budget_complete
        report = state.reports.get("itinerary")
        assessment = assess_costs(getattr(report, "cost_items", []), state.context.constraints.total_budget)
        if not isinstance(report, ItineraryReport) or not assessment or not retained_budget_complete(state):
            return ("I don't have a complete compatible cost estimate to reuse.", False)
        report = reconcile_itinerary_accommodation(report, state.context, state.reports.get("hotel"))
        display = normalize_itinerary_costs(report, state.context, budget_only=True).model_copy(update={"days": []})
        return compact_report(action, display, footnotes, context=state.context, message=message).replace(
            "**Suggested itinerary**", "**Estimated trip cost**", 1), True
    if view == "recap" and action in {Capability.TRANSPORT, Capability.HOTEL, Capability.ITINERARY}:
        report = state.reports.get(action.value)
        if report is not None and report.report_type == action.value:
            if (action == Capability.TRANSPORT and
                    any("Earlier local mobility research is reference only" in x for x in report.limitations)
                    and flight_only_question(message)):
                return ("The retained research covers local mobility only. I don't have a compatible flight estimate to recap.", False)
            if action == Capability.ITINERARY:
                from trip_planner.services.structured_output import explicit_final_recap
                if explicit_final_recap(message) and not getattr(report, "days", []):
                    return ("I don't have a day-by-day trip plan to summarize yet. Ask me to prepare the itinerary first.", False)
                if explicit_final_recap(message) and isinstance(report, ItineraryReport):
                    from trip_planner.services.budget import reconcile_itinerary_accommodation
                    report = reconcile_itinerary_accommodation(report, state.context, state.reports.get("hotel"))
                    return shareable_itinerary(report, state.context, footnotes), True
            if action == Capability.ITINERARY:
                from trip_planner.services.budget import reconcile_itinerary_accommodation
                report = reconcile_itinerary_accommodation(report, state.context, state.reports.get("hotel"))
            if action == Capability.HOTEL:
                from trip_planner.services.budget import guard_hotel_shortlist, retained_cost_items
                report, _ = guard_hotel_shortlist(report, state.context, retained_cost_items(state))
            return ("Here is the earlier research, not a fresh lookup.\n\n"
                    + compact_report(action, report, footnotes, context=state.context, message=message), True)
    return ("I don't have compatible retained research for that request. Would you like a fresh lookup?", False)


def record_only_request(message):
    """A narrow explicit presentation boundary, not an action router."""
    return bool(re.search(
        r"\b(?:just|only)\s+(?:record|save|update|note|confirm|change)\b"
        r"|\brecord this trip\b|\bkeep everything else unchanged\b"
        r"|\b(?:do not|don't)\s+(?:plan(?: again)?|replan|research|ask(?: any)?(?: follow.up)? questions)\b",
        message, re.I))


def _date_text(value):
    return f"{value.day} {value.strftime('%B %Y')}"


def _date_span(start, end):
    if start.year == end.year and start.month == end.month:
        return _date_text(start) if start == end else f"{start.day}–{_date_text(end)}"
    return f"{_date_text(start)} to {_date_text(end)}"


def setup_acknowledgement(ctx, fields, *, prior=None, message=""):
    """Confirm validated facts and ask at most one useful setup question.

    An acknowledgement must not claim unverified updates or invent counts.
    Corrections and requests to record only never volunteer another question.
    """
    fields = set(fields)
    parts = []
    previously_set = False
    if prior is not None:
        previously_set = any(field in fields and getattr(prior, field, None) is not None
                             and getattr(prior, field, None) != getattr(ctx, field, None)
                             for field in ("origin", "destination", "destination_country",
                                           "start_date", "return_date", "duration_days", "travel_window"))
    if {"start_date", "return_date"} & fields:
        if ctx.start_date and ctx.return_date:
            parts.append(f"Your trip dates are {_date_span(ctx.start_date, ctx.return_date)}.")
        elif "start_date" in fields and ctx.start_date:
            parts.append(f"You'll leave on {_date_text(ctx.start_date)}.")
        elif "return_date" in fields and ctx.return_date:
            parts.append(f"You'll return on {_date_text(ctx.return_date)}.")
    if "travel_window" in fields and ctx.travel_window:
        parts.append(f"You're thinking of travelling {ctx.travel_window}.")
    if {"origin", "duration_days", "travel_scope"} & fields:
        duration = f"{ctx.duration_days}-day " if ctx.duration_days and "duration_days" in fields else ""
        scope = f"{ctx.travel_scope} " if ctx.travel_scope else ""
        origin = f" from {ctx.origin}" if ctx.origin and "origin" in fields else ""
        if duration or origin or ("travel_scope" in fields and scope):
            article = "an" if not duration and scope.startswith("international") else "a"
            parts.append(f"Let's plan {article} {duration}{scope}trip{origin}.")
    if {"destination", "destination_country"} & fields and ctx.destination:
        destination = ctx.destination
        if ctx.destination_country and normalize_text(ctx.destination_country) not in normalize_text(destination):
            destination += f", {ctx.destination_country}"
        if prior and prior.destination and prior.destination != ctx.destination:
            parts.append(f"We'll switch from {prior.destination} to {destination}.")
        else:
            parts.append(f"Let's focus on {destination}.")
    if {"adults", "children_count", "children_ages", "party_size"} & fields and ctx.travellers:
        t = ctx.travellers
        people = []
        if t.adults is not None:
            people.append(f"{t.adults} adult{'s' if t.adults != 1 else ''}")
        if t.children_count is not None:
            child = f"{t.children_count} {'child' if t.children_count == 1 else 'children'}"
            if t.children_ages:
                child += " (age" + ("s " if len(t.children_ages) > 1 else " ") + ", ".join(map(str, t.children_ages)) + ")"
            people.append(child)
        if people:
            parts.append("I'll plan for " + " and ".join(people) + ".")
    elif "party_size" in fields and ctx.party_size is not None:
        parts.append(f"I'll plan for {ctx.party_size} traveller{'s' if ctx.party_size != 1 else ''}.")
    if "travel_style" in fields and ctx.preferences.travel_style and not (
            {"adults", "children_count", "children_ages", "party_size"} & fields):
        style = ctx.preferences.travel_style
        parts.append(f"I'll keep your {style} travel preferences in mind.")
    if "total_budget" in fields and ctx.constraints.total_budget:
        b = ctx.constraints.total_budget
        parts.append(f"I'll use {b.currency} {b.amount:,} as the total budget.")
    interests = ctx.preferences.preferred_activities if "preferred_activities" in fields else []
    diet = ctx.preferences.dietary_preferences if "dietary_preferences" in fields else []
    if interests or diet:
        fragments = []
        if interests:
            fragments.append("experiences such as " + ", ".join(interests))
        if diet:
            fragments.append("food options that suit your preferences (" + ", ".join(diet) + ")")
        parts.append("I'll look for " + " and ".join(fragments) + ".")
    if "max_drive_hours" in fields and ctx.max_drive_hours is not None:
        parts.append(f"I'll keep your {ctx.max_drive_hours:g}-hour driving limit in mind.")
    if "max_flight_hours" in fields and ctx.constraints.max_flight_hours is not None:
        parts.append(f"I'll keep your {ctx.constraints.max_flight_hours:g}-hour flight limit in mind.")
    if "mobility_preferences" in fields and ctx.mobility_preferences:
        parts.append("I'll take your transport preferences into account.")
    if "accommodation_preferences" in fields and ctx.accommodation_preferences:
        parts.append("I'll keep those accommodation preferences in mind.")
    reply = " ".join(parts) if parts else "Got it, I've updated your trip details."
    if record_only_request(message) or previously_set:
        return reply, None
    if not ctx.origin:
        question = "Where will you be travelling from?"
    elif not ctx.duration_days:
        question = "How many days are you planning to travel?"
    elif (ctx.travellers is None and ctx.party_size is None
          and ctx.preferences.travel_style not in {"solo", "couple"}):
        question = "Who will be travelling with you?"
    elif ctx.constraints.total_budget is None and not ctx.destination:
        question = "What is your approximate total trip budget?"
    elif not ctx.destination and not ctx.preferences.preferred_activities:
        question = "What types of experiences does your family enjoy?" if ctx.preferences.travel_style == "family" else "What types of experiences do you enjoy?"
    elif not ctx.destination:
        question = "How far are you comfortable travelling?"
        if ctx.constraints.max_flight_hours is not None or ctx.max_drive_hours is not None or ctx.constraints.excluded_countries:
            question = "Shall I suggest a few destinations that fit?"
    elif not ctx.start_date and not ctx.travel_window:
        question = "When are you thinking of travelling?"
    else:
        question = None
    return reply, question