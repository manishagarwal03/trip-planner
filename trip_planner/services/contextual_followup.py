"""Typed, bounded follow-ups over previously validated web-generated research.

The Concierge handles general language. These exact observed follow-ups are
safe local reuse/clarification paths, never authorization for a paid lookup.
"""
import re
from dataclasses import dataclass
from trip_planner.models.conversation import Capability, RouterDecision
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.models.plan import ItineraryReport
from trip_planner.services.budget import assess_costs, comparable_room_rates, hotel_budget_findings, hotel_budget_status, BLOCKED_HOTEL_BUDGET, retained_cost_items
from trip_planner.services.candidate_validation import normalize_text
from trip_planner.services.conversation import DATE_REFERENCE, retained_hotel_names

BEST_VALUE = re.compile(
    r"\s*(?:please )?which (?:of (?:these|those) )?(?:hotel|resort|property|stay)s? "
    r"(?:provides?|offers?|gives?|is|has) (?:the )?best value(?: for money)?[?!. ]*",
    re.I)
AMBIGUOUS_ACTIVITIES = re.compile(
    r"\s*(?:what|which) activities (?:can|could|should) (?:we|I) "
    r"(?:do|enjoy|try) there(?: with (?:our|my|the) (?:child|children|kid|kids|family))?[?!. ]*", re.I)
COST_RECAP = re.compile(
    r"\s*(?:(?:can|could) you )?(?:give|show|provide) (?:me |us )?(?:an? |the )?"
    r"(?:approximate |rough |estimated )?cost breakdown(?: for (?:the |our |this )?(?:whole |entire )?trip)?[?!. ]*", re.I)


# An affirmative has no action of its own. Resolve only a single closed
# offer actually displayed on the immediately preceding turn. General
# conversation and new/compound requests stay with the Concierge.
_AFFIRMATIVE = re.compile(r"\s*(?:yes(?:,? please)?|sure|go ahead|please do)[.! ]*\s*", re.I)
_HOTEL_OFFER = re.compile(
    r"(?:would you like me to|shall I|should I|do you want me to) compare "
    r"(?:the )?(one|two|three|four|five|[1-5]) (?:family-friendly )?(?:resorts|hotels)"
    r"(?: (?:for your family|for your trip|for you))?\?"
    , re.I)


@dataclass(frozen=True)
class AcceptedOffer:
    action: Capability
    request: str
    candidate_limit: int
    research_scope: str = ""


def accepted_offer(state, message):
    """Bind a literal affirmative to a closed, displayed hotel offer.

    No action inferred from a prior user message, generic acknowledgement or
    multi-option question. Existing history is the one-turn binding: no new
    durable offer store or provider schema. Never authorize a paid lookup.
    """
    if (not _AFFIRMATIVE.fullmatch(message) or state.pending_actions
            or not state.context.destination or not state.history
            or state.history[-1].role != "assistant"
            or any(e.kind not in {"search", "extract"} for e in state.evidence)):
        return None
    previous = state.history[-1].text.strip()
    # One question only, at the actual end of the answer. Do not take a
    # quoted/example question or one of multiple questions as an offer.
    if previous.count("?") != 1:
        return None
    tail = re.split(r"(?<=[.!])\s+|\n+", previous)[-1].strip()
    match = _HOTEL_OFFER.fullmatch(tail)
    if not match:
        # Permit an explicitly named confirmed destination in the offer.
        suffix = " in " + state.context.destination + "?"
        if tail.casefold().endswith(suffix.casefold()):
            match = _HOTEL_OFFER.fullmatch(tail[:-len(suffix)] + "?")
    if not match:
        return None
    number = match[1].casefold()
    count = int(number) if number.isdigit() else {"one":1,"two":2,"three":3,"four":4,"five":5}[number]
    if count != 3:
        return None  # only the reproduced three-option offer, within hotel report cap
    report = web_hotel_report(state)
    if (report or "compare the " in match[0].casefold()) and (
            report is None or len(report.hotels) != count):
        return None  # clarify with Concierge rather than replace an unclear shortlist
    scope = "hotel_compare" if report else ""
    qualifier = "family-friendly " if "family-friendly" in match[0].casefold() else ""
    return AcceptedOffer(Capability.HOTEL,
        f"Compare {count} {qualifier}hotels or resorts for the confirmed trip.", count, scope)


def web_hotel_report(state):
    report = state.reports.get("hotel")
    if (isinstance(report, HotelResearchReport) and report.hotels
            and not any(e.kind not in {"search", "extract"} for e in state.evidence)):
        return report
    return None


def hotel_summaries(state):
    report = web_hotel_report(state)
    if not report:
        return []
    return [{"name": h.name, "rationale": h.rationale[:200],
             "amenities": [a[:80] for a in h.amenities[:5]],
             "family_friendly": h.family_friendly, "parking": h.parking_available,
             "vegetarian_breakfast": h.vegetarian_breakfast,
             "price_basis": h.price_basis if h.price_evidence_ids and DATE_REFERENCE not in report.limitations else None,
             "nightly_price": (h.estimated_nightly_price.model_dump(mode="json")
                               if h.estimated_nightly_price and h.price_evidence_ids and h.price_basis
                               and DATE_REFERENCE not in report.limitations else None)}
            for h in report.hotels[:3]]


def matched_hotel(state, name):
    report = web_hotel_report(state)
    if not report or not name:
        return None
    matches = [h for h in report.hotels if normalize_text(h.name) == normalize_text(name)]
    return matches[0] if len(matches) == 1 else None


def hotel_eligible(h, ctx, cost_items=()):
    """Reject known conflicts; unknowns remain explicitly unconfirmed."""
    prefs = " ".join(ctx.accommodation_preferences + ctx.preferences.dietary_preferences + ctx.mobility_preferences).casefold()
    children = ctx.travellers and (ctx.travellers.children_count or 0) > 0
    family = children or (ctx.preferences.travel_style or "").casefold() == "family"
    return not (family and h.family_friendly is False
                or re.search(r"\b(?:parking|car|driv\w*)\b", prefs) and h.parking_available is False
                or "vegetarian" in prefs and h.vegetarian_breakfast is False
                or hotel_budget_status(h, ctx, cost_items) in BLOCKED_HOTEL_BUDGET)


def priced_choice(hotels, ctx, *, valid_ids, cost_items=()):
    """Provisional cheapest suitable quoted rate; never assert true best value.

    Require every candidate's comparable currency and a grounded indicative
    quote with matching explicit room price basis. Occupancy and inclusions
    remain unconfirmed; explain that limitation.
    Exclude indicated failures of requested family, parking or dietary needs.
    """
    if len(hotels) < 2 or len({normalize_text(h.name) for h in hotels}) != len(hotels):
        return None
    if any(not h.estimated_nightly_price or not h.price_basis
           or not set(h.price_evidence_ids) & valid_ids
           for h in hotels):
        return None
    if not comparable_room_rates(hotels):
        return None
    currencies = {h.estimated_nightly_price.currency for h in hotels}
    budget = ctx.constraints.total_budget
    if len(currencies) != 1 or (budget and budget.currency not in currencies):
        return None
    eligible = [h for h in hotels if hotel_eligible(h, ctx, cost_items)]
    if not eligible:
        return None
    eligible.sort(key=lambda h: h.estimated_nightly_price.amount)
    if len(eligible) > 1 and eligible[0].estimated_nightly_price.amount == eligible[1].estimated_nightly_price.amount:
        return None
    return eligible[0]


def value_reply(hotels, ctx, footnotes, *, valid_ids, cost_items=()):
    choice = priced_choice(hotels, ctx, valid_ids=valid_ids, cost_items=cost_items)
    if choice is None:
        if hotels and all(hotel_budget_status(h, ctx, cost_items) in BLOCKED_HOTEL_BUDGET for h in hotels):
            return ("I can't identify a budget-suitable stay from these quoted prices. "
                    "Let's look for lower-priced family rooms or nearby lodges; no cheaper rate is confirmed.", None)
        return ("I can't identify one best-value stay from the available prices. "
                "We need comparable family-room rates and inclusions for your dates. "
                "The nightly rate alone doesn't tell us whether the whole trip fits your budget.", None)
    finding = hotel_budget_findings([choice], ctx, cost_items)[0]
    footnotes.associate_place("hotels", choice.name, choice.location, choice.evidence_ids + finding.evidence_ids, single=True)
    return (f"**My provisional pick: {choice.name}.**\n\n"
            + finding.detail + footnotes.cite(choice.evidence_ids + finding.evidence_ids)
            + "\n\nThis has the lowest indicated nightly rate among the eligible priced options. "
            "Check like-for-like family-room inclusions and other trip costs before choosing; "
            "this is not a confirmed best-value ranking or availability check.", choice.name)


def selected_hotel_reply(hotel, ctx, footnotes, cost_items=()):
    """One model-selected retained hotel, using typed facts rather than invented ranking."""
    fact = hotel_budget_findings([hotel], ctx, cost_items)[0]
    footnotes.associate_place("hotels", hotel.name, hotel.location, hotel.evidence_ids + fact.evidence_ids, single=True)
    amenities = (" Indicated amenities: " + "; ".join(hotel.amenities[:5]) + ".") if hotel.amenities else ""
    return (f"**My provisional pick: {hotel.name}.**\n\n"
            + fact.detail + amenities + footnotes.cite(hotel.evidence_ids + fact.evidence_ids)
            + "\n\nThis is a preference-based suggestion from the retained shortlist, not a verified best-value or booking result.")


def hotel_activities_reply(hotel, footnotes, *, researched=False):
    from trip_planner.services.hotel_activities import activity_amenities
    activities = activity_amenities(hotel)
    if not activities:
        return (f"I couldn't confirm specific activities at {hotel.name}. "
                "Check directly with the resort for child-friendly options; I won't assume that nearby attractions are on the property.")
    restrictions = [x for x in hotel.limitations if re.search(
        r"\b(?:activit\w*|age|child\w*|open\w*|clos\w*|supervis\w*|safari|walk\w*|pool|fees?|season\w*|book\w*|inclus\w*)\b", x, re.I)]
    return (f"**At {hotel.name}**\n\nActivities and facilities reported at the resort:\n"
            + "\n".join("- " + item for item in activities) + footnotes.cite(hotel.evidence_ids)
            + ("\n\n" + " ".join(restrictions) if restrictions else "")
            + ("\n\nI found only this one reported activity." if researched and len(activities) == 1 else "")
            + "\n\nConfirm which facilities are currently open, suitable for your child and included in your stay. "
            "These are resort facilities, not activities around the destination.")


def retained_budget_complete(state):
    if any(e.kind not in {"search", "extract"} for e in state.evidence):
        return False
    report = state.reports.get("itinerary")
    if not isinstance(report, ItineraryReport) or DATE_REFERENCE in report.limitations:
        return False
    assessment = assess_costs(report.cost_items, state.context.constraints.total_budget)
    return bool(assessment and assessment.complete)


def hotel_reference(state, message):
    """Match a literal name or an ordinal in the retained hotel shortlist."""
    report = web_hotel_report(state)
    if report is None:
        return None
    text = normalize_text(message).strip(" .!?")
    # Only standalone positive selection phrases. No broad substring matching.
    text = re.sub(r"^(?:let['’]s go with|we(?:'ll| will) go with|i choose|we choose|i pick|we pick)\s+", "", text)
    name = matched_hotel(state, text)
    if name:
        return name
    match = re.fullmatch(r"(?:the )?(?:option )?(first|second|third|[1-3])(?: one| option| resort| hotel)?", text)
    if not match:
        return None
    index = {"first":1,"second":2,"third":3,"1":1,"2":2,"3":3}[match[1]]
    # Ordinals refer to the earlier full shortlist, not the single pick.
    # If a single option was just recommended, demand explicit hotel ordinal.
    if state.recent_hotel_candidate and not state.activity_reference_pending and not re.search(r"\b(?:resort|hotel)\b", text):
        return None
    return report.hotels[index-1] if index <= len(report.hotels) else None


def local_followup(state, message):
    """Return a narrow local decision and reference outcome, or defer to LLM."""
    if (state.pending_actions
            or any(e.kind not in {"search", "extract"} for e in state.evidence)):
        return None, ""
    report = web_hotel_report(state)
    def reuse(view, action, candidate=""):
        return RouterDecision(execution_type="specialist", actions=[action],
            intent_quote=message, retained_view=view, selected_candidate=candidate), view
    def clarify(question, outcome):
        return RouterDecision(execution_type="clarification", follow_up_question=question), outcome
    from trip_planner.services.structured_output import explicit_final_recap
    if explicit_final_recap(message):
        itinerary = state.reports.get("itinerary")
        if isinstance(itinerary, ItineraryReport) and itinerary.days and state.context.destination:
            return reuse("recap", Capability.ITINERARY)
        return RouterDecision(execution_type="direct_reply",
            reply="I don't have a saved day-by-day plan to summarize yet. The itinerary needs to be prepared first."), "recap_unavailable"
    if not state.context.destination:
        return None, ""
    # Respect a standalone explicit instruction to ask before researching.
    # This consent boundary is narrower than general intent interpretation.
    if re.fullmatch(r"\s*(?:I haven['’]t selected a resort[.!]\s+)?"
                    r"please ask me whether I want you to compare three (?:resorts|hotels) before researching[.!? ]*",
                    message, re.I):
        return clarify("Would you like me to compare three resorts?", "comparison_offer")
    offer = accepted_offer(state, message)
    if offer:
        return RouterDecision(execution_type="specialist", actions=[offer.action],
            intent_quote=message, candidate_limit=offer.candidate_limit,
            research_scope=offer.research_scope), "accepted_hotel_offer"
    if _AFFIRMATIVE.fullmatch(message) and state.history and state.history[-1].role == "assistant":
        last = state.history[-1].text.strip()
        question = re.split(r"(?<=[.!])\s+|\n+", last)[-1]
        if question.endswith("?") and re.search(r"\bor\b", question, re.I) and not re.search(r"\bor not\?$", question, re.I):
            return clarify("Which of those options would you like me to help with?", "reference_unclear")
    if report and state.recent_research_subject == "hotel" and AMBIGUOUS_ACTIVITIES.fullmatch(message):
        hotel = matched_hotel(state, state.recent_hotel_candidate)
        place = hotel.name if hotel else "the resort"
        return clarify(f"Do you mean activities at {place}, or around {state.context.destination}?", "activity_scope_needed")
    if state.activity_reference_pending and report:
        text = normalize_text(message).strip(" .!?")
        hotel = hotel_reference(state, message)
        if not hotel and text in {"at the resort you recommended", "the resort you recommended",
                                 "at your recommended resort", "at the hotel you recommended",
                                 "your recommended hotel", "your recommended resort"}:
            hotel = matched_hotel(state, state.recent_hotel_candidate)
            if not hotel:
                return clarify("Which resort from our earlier shortlist do you mean?", "activity_scope_needed")
        if not hotel and text in {"resort", "hotel", "at the resort", "at the hotel", "at resort", "at hotel",
                                 "resort activities", "hotel activities", "at the property", "in the resort"}:
            hotel = matched_hotel(state, state.recent_hotel_candidate)
            if not hotel and len(report.hotels) == 1:
                hotel = report.hotels[0]
            if not hotel:
                return clarify("Which resort do you mean: " + ", ".join(retained_hotel_names(state)) + "?", "activity_scope_needed")
        if hotel:
            return reuse("hotel_activities", Capability.HOTEL, hotel.name)
        city = normalize_text(state.context.destination)
        if text in {"around " + city, "in " + city, city, "the destination", "around the destination",
                    "in town", "around town", "destination activities"}:
            return RouterDecision(execution_type="specialist", actions=[Capability.ITINERARY],
                                  intent_quote=message, research_scope="activities_only"), "activity_destination"
    if report and state.recent_research_subject == "hotel" and not state.activity_reference_pending:
        hotel = hotel_reference(state, message)
        if hotel:
            return RouterDecision(execution_type="direct_reply", selected_candidate=hotel.name,
                reply=f"You're referring to {hotel.name} from our earlier resort shortlist. We can explore that property next; no booking has been made."), "hotel_reference"
        if re.fullmatch(r"(?:the )?(?:option )?(?:first|second|third|[1-3])(?: one| option)?[.!? ]*", message, re.I):
            return clarify("Do you mean an option from the resort shortlist or the earlier destination shortlist?", "reference_unclear")
    if report and DATE_REFERENCE not in report.limitations and BEST_VALUE.fullmatch(message):
        valid_ids = {e.evidence_id for e in state.evidence if e.kind in {"search", "extract"}}
        if priced_choice(report.hotels, state.context, valid_ids=valid_ids, cost_items=retained_cost_items(state)):
            return reuse("hotel_pick", Capability.HOTEL)
    itinerary = state.reports.get("itinerary")
    if isinstance(itinerary, ItineraryReport) and COST_RECAP.fullmatch(message) and retained_budget_complete(state):
        return reuse("budget_recap", Capability.ITINERARY)
    return None, ""