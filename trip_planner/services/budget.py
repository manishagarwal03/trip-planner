"""Deterministic trip-cost arithmetic over indicative, whole-party estimates.

No FX, room occupancy, booking availability or live pricing is inferred.
Unknown cost categories are never treated as zero.
"""
from dataclasses import dataclass
from decimal import Decimal
import re

from trip_planner.models.specialist import Finding

CORE = ("transport", "accommodation", "meals", "activities")
ORDER = (*CORE, "other", "contingency")
LABELS = {"transport": "Transport", "accommodation": "Accommodation",
          "meals": "Meals", "activities": "Activities", "other": "Other costs",
          "contingency": "Contingency"}
# Cost claims belong to typed fields, not a second unvalidated prose total.
_COST = re.compile(r"\b(?:budget|affordab\w*|costs?|price[sd]?|tariffs?|fares?|expenses?|spend\w*|nightly|rates?|INR|AED|USD|EUR)\b|[₹$€£]", re.I)


def _money(currency, amount):
    return f"{currency} {amount:,}"


@dataclass(frozen=True)
class CostAssessment:
    currency: str
    minimum: Decimal
    maximum: Decimal
    complete: bool
    missing: tuple[str, ...]
    status: str


def trip_nights(ctx):
    if ctx.start_date and ctx.return_date:
        return (ctx.return_date - ctx.start_date).days
    return ctx.duration_days - 1 if ctx.duration_days is not None else None


def assess_costs(items, budget=None):
    """Return None for invalid, duplicate or incomparable ranges."""
    if not items or len(items) > len(ORDER):
        return None
    categories = [i.category for i in items]
    currencies = {m.currency for i in items for m in (i.minimum, i.maximum)}
    if (len(set(categories)) != len(categories) or len(currencies) != 1
            or any(not i.minimum.amount.is_finite() or not i.maximum.amount.is_finite()
                   or i.minimum.amount > i.maximum.amount for i in items)):
        return None
    currency = next(iter(currencies))
    low = sum((i.minimum.amount for i in items), Decimal(0))
    high = sum((i.maximum.amount for i in items), Decimal(0))
    missing = tuple(c for c in CORE if c not in categories)
    status = "unknown"
    if budget and currency == budget.currency:
        if low > budget.amount:
            status = "exceeds"
        elif not missing:
            status = "within_estimate" if high <= budget.amount else "may_exceed"
    return CostAssessment(currency, low, high, not missing, missing, status)


def cost_findings(items, ctx):
    assessment = assess_costs(items, ctx.constraints.total_budget)
    if assessment is None:
        return [Finding(title="Trip estimate", detail="A consistent cost breakdown is not available; I cannot confirm whether the trip fits your budget.")]
    out = []
    for item in sorted(items, key=lambda i: ORDER.index(i.category)):
        lo, hi = item.minimum.amount, item.maximum.amount
        value = _money(assessment.currency, lo)
        if hi != lo:
            value += "–" + _money(assessment.currency, hi)
        # A supplied assumption may contain currencies or affordability
        # claims contrary to the structured totals. Omit such prose rather
        # than let it reintroduce a second unvalidated monetary result.
        assumption = item.assumption if not _COST.search(item.assumption) else "Confirm the cost assumptions and inclusions."
        out.append(Finding(title=LABELS[item.category], detail=f"{value} (illustrative whole-party estimate). {assumption}", evidence_ids=item.evidence_ids))
    total = _money(assessment.currency, assessment.minimum)
    if assessment.maximum != assessment.minimum:
        total += "–" + _money(assessment.currency, assessment.maximum)
    status = {
        "exceeds": "Even the lowest included estimate exceeds your budget.",
        "within_estimate": "The supplied estimates are within your budget, but this is not a confirmed trip price.",
        "may_exceed": "The upper estimate exceeds your budget.",
        "unknown": "Overall budget fit cannot be confirmed.",
    }[assessment.status]
    missing = (" Missing estimates: " + ", ".join(LABELS[c].lower() for c in assessment.missing) + "."
               if assessment.missing else "")
    if not any(i.category == "contingency" for i in items):
        missing += " No separate contingency is included."
    out.append(Finding(title="Estimated total" if assessment.complete else "Partial estimated subtotal",
                       detail=f"{total}. {status}{missing} Confirm applicable taxes, inclusions and availability before booking."))
    return out


def normalize_itinerary_costs(report, ctx, *, budget_only=False):
    """Replace uncontrolled financial findings with locally computed ones.

    Retain nonfinancial itinerary facts; for a standalone cost request show
    only the typed cost result. Older or incomplete reports remain readable
    but are not treated as an established budget estimate.
    """
    if not hasattr(report, "cost_items"):
        return report
    if not budget_only and not report.cost_items and not ctx.constraints.total_budget:
        return report
    if not budget_only and not report.days and not report.cost_items:
        return report  # activities-only research
    findings = [] if budget_only else [
        f for f in report.findings if not _COST.search(f.title + " " + f.detail)]
    findings.extend(cost_findings(report.cost_items, ctx))
    # Retain limitations as supplied: financial uncertainty is material.
    return report.model_copy(update={"findings": findings})


def hotel_rate_unit(price_basis):
    """Classify explicit rate units only; no assumed occupancy or child rate.

    Older reports use free-text price_basis. A room description does not
    override an explicit per-person rate; contradictory units stay unknown.
    """
    basis = (price_basis or "").casefold()
    person = bool(re.search(r"\b(?:per|each)[ -]+(?:person|guest|adult|child|travell?er|pax)\b|"
                            r"\b(?:person|guest|adult|child|travell?er|pax)\s*/\s*night\b|"
                            r"\bpppn\b|\bpp\b|\bp\.p\.(?=\s|$)", basis))
    explicit_room = bool(re.search(r"\b(?:per|each)[ -]room\b|\broom\s*/\s*night\b", basis))
    # An explicit non-nightly or non-room unit, or variable/mixed pricing,
    # cannot be safely converted to a nightly family accommodation estimate.
    if re.search(r"\b(?:per[ -]+(?:stay|package|family|group|couple|bed|week|month|day|hour)|"
                 r"(?:per|each)\s+night\s+or)\b", basis):
        return None
    if person and explicit_room:
        return None
    if person:
        return "person"
    if explicit_room or re.search(r"\broom (?:rate|price|tariff)\b|\bone room\b", basis):
        return "room"
    return None


def comparable_room_rates(hotels):
    """A provisional price comparison requires the same explicit room basis.

    Matching wording is deliberately conservative; it is not confirmation
    that taxes, family occupancy, dates or inclusions match.
    """
    return bool(hotels and all(hotel_rate_unit(h.price_basis) == "room" for h in hotels)
                and len({" ".join(h.price_basis.casefold().split()) for h in hotels}) == 1)


def hotel_budget_findings(hotels, ctx, cost_items=()):
    """Price × nights is an accommodation estimate only, not a full-trip cost.

    Keep each quoted price tied to its own property. Do not assume the rate
    covers the whole party or that the remainder covers other expenses.
    """
    nights = trip_nights(ctx)
    budget = ctx.constraints.total_budget
    result = []
    for hotel in hotels:
        rate = hotel.estimated_nightly_price
        detail = "Comparable nightly pricing is not established."
        if rate is not None and hotel.price_basis and hotel.price_evidence_ids:
            detail = f"Indicative nightly rate: {_money(rate.currency, rate.amount)} ({hotel.price_basis})."
            unit = hotel_rate_unit(hotel.price_basis)
            if nights is not None and nights > 0 and unit:
                stay = rate.amount * nights
                label = "one person at the quoted rate" if unit == "person" else "one room"
                detail += f" At that rate, {nights} nights cost {_money(rate.currency, stay)} for {label}."
                if unit == "person":
                    detail += " This is not the family total; confirm rates for every traveller, including children, before comparing with the trip budget."
                elif budget and budget.currency == rate.currency:
                    remaining = budget.amount - stay
                    if remaining < 0:
                        detail += " Even one room at this rate would exceed the trip budget."
                    elif remaining == 0:
                        detail += " Even one room at this rate would use the entire trip budget."
                    else:
                        detail += (f" If one room at this rate covers every traveller, the remaining trip budget would be "
                                   f"{_money(rate.currency, remaining)} before taxes and other costs. "
                                   "Family occupancy and charges are not confirmed.")
                if budget and budget.currency != rate.currency:
                    detail += " The price and budget currencies differ; no budget comparison is made."
            elif unit is None:
                detail += " The price unit is unclear; confirm whether it covers one room or one person. No stay total or budget remainder is calculated."
            elif nights is None:
                detail += " Trip nights are not established."
        warning = hotel_budget_warning(hotel, ctx, cost_items)
        if warning:
            detail += " " + warning
        if hotel.family_friendly is True:
            detail += " Family facilities indicated."
        if hotel.parking_available is True:
            detail += " Parking indicated."
        if hotel.vegetarian_breakfast is True:
            detail += " Vegetarian breakfast indicated."
        detail += " Room occupancy, taxes, inclusions and availability are unconfirmed."
        result.append(Finding(title=hotel.name, detail=detail, evidence_ids=hotel.price_evidence_ids))
    available = [h for h in hotels if h.estimated_nightly_price is not None and h.price_basis
                 and h.price_evidence_ids]
    note = ""
    if (len(available) >= 2 and comparable_room_rates(available)
            and len({h.estimated_nightly_price.currency for h in available}) == 1):
        cheapest = min(available, key=lambda h: h.estimated_nightly_price.amount)
        if (hotel_budget_status(cheapest, ctx, cost_items) not in BLOCKED_HOTEL_BUDGET
                and sum(h.estimated_nightly_price.amount == cheapest.estimated_nightly_price.amount for h in available) == 1):
            note = f"{cheapest.name} has the lowest reported nightly rate among the priced options; it is a candidate to check first, not a confirmed best-value choice. "
    result.append(Finding(title="Overall value", detail=note + "A full-trip budget fit and definitive best-value ranking cannot be confirmed from nightly rates alone. Compare like-for-like family-room quotes and non-accommodation costs."))
    return result


def safe_hotel_comparison(report, retained_hotels, ctx, cost_items=()):
    """Do not accept a prose affordability ranking in place of actual rates."""
    by_name = {h.name.casefold().strip(): h for h in report.hotels}
    hotels = []
    for h in retained_hotels:
        current = by_name.get(h.name.casefold().strip())
        hotels.append(current if current and current.estimated_nightly_price is not None else h)
    return report.model_copy(update={"hotels": hotels, "findings": hotel_budget_findings(hotels, ctx, cost_items)})


# These are conditional affordability checks, not hotel availability or booking
# decisions. A quoted unit is never silently treated as a whole-party room.
BLOCKED_HOTEL_BUDGET = {"unit_exceeds", "unclear_high", "estimate_conflict"}


def retained_cost_items(state):
    """Use only compatible retained estimates; context invalidation owns freshness."""
    from trip_planner.services.conversation import DATE_REFERENCE
    if any(e.kind not in {"search", "extract"} for e in state.evidence):
        return []
    report = state.reports.get("itinerary")
    if not report or DATE_REFERENCE in report.limitations:
        return []
    return getattr(report, "cost_items", [])


def accommodation_limits(items, ctx):
    """Return the room allowance after estimated non-room expenses, if complete.

    Lower allowance uses upper non-room estimate; upper allowance uses lower.
    Both are illustrative whole-party stay allowances, not quoted hotel rates.
    """
    budget = ctx.constraints.total_budget
    assessment = assess_costs(items, budget)
    if not budget or not assessment or not assessment.complete or assessment.currency != budget.currency:
        return None
    other = [i for i in items if i.category != "accommodation"]
    return (budget.amount - sum((i.maximum.amount for i in other), Decimal(0)),
            budget.amount - sum((i.minimum.amount for i in other), Decimal(0)))


def hotel_budget_status(hotel, ctx, cost_items=()):
    budget, nights, rate = ctx.constraints.total_budget, trip_nights(ctx), hotel.estimated_nightly_price
    if not budget or not nights or nights <= 0 or not rate or not hotel.price_evidence_ids or not hotel.price_basis:
        return "unknown"
    if rate.currency != budget.currency:
        return "unknown"
    unit = hotel_rate_unit(hotel.price_basis)
    # Do not compute or display a stay total from an unknown unit. A high
    # quoted nightly figure is still a poor default recommendation.
    if rate.amount >= budget.amount / nights:
        return "unit_exceeds" if unit else "unclear_high"
    if unit != "room":
        return "unknown"
    limits = accommodation_limits(cost_items, ctx)
    if limits is None:
        return "unknown"
    stay = rate.amount * nights
    if stay > limits[1]:
        return "estimate_conflict"
    if stay > limits[0]:
        return "may_exceed"
    return "conditional_fit"


def hotel_budget_warning(hotel, ctx, cost_items=()):
    return {
        "unit_exceeds": "At the quoted rate, even one applicable rate unit would use up or exceed the whole trip budget; not a budget recommendation.",
        "unclear_high": "The quoted nightly figure is at or above the entire trip budget divided by the number of nights, even before other expenses. The price unit is unclear; not a budget recommendation.",
        "estimate_conflict": "Even one room at this rate exceeds the remaining accommodation allowance after the lower estimated non-room expenses; not a budget recommendation.",
        "may_exceed": "One room at this rate may exceed the accommodation allowance after estimated non-room expenses.",
        "conditional_fit": "One room at this rate is within the illustrative accommodation allowance; family occupancy, taxes and inclusions remain unconfirmed.",
        "unknown": "",
    }[hotel_budget_status(hotel, ctx, cost_items)]


def hotel_search_budget_finding(ctx, items):
    limits = accommodation_limits(items, ctx)
    nights = trip_nights(ctx)
    if limits is None or not nights or nights <= 0:
        return None
    currency = ctx.constraints.total_budget.currency
    low, high = (max(Decimal(0), x) for x in limits)
    return Finding(title="Illustrative accommodation allowance",
        detail=f"After retained estimated non-room expenses, the whole-party stay allowance is "
        f"{_money(currency, low)}–{_money(currency, high)} for {nights} nights. "
        "Aim for the lower allowance; this is a planning target, not a hotel quote. "
        "Check the entire party, inclusions and taxes.")


HOTEL_BUDGET_NOTES = ("None of these quoted stays", "A stay within your total budget", "Accommodation allowances are estimates", "Options marked not a budget recommendation")
_HOTEL_ALLOWANCE_NOTES = ("Even one room at this rate exceeds the remaining accommodation allowance",
                          "One room at this rate may exceed the accommodation allowance",
                          "One room at this rate is within the illustrative accommodation allowance")


def strip_hotel_budget_annotations(report):
    """Generated annotations are views of current estimates, not durable facts."""
    return report.model_copy(update={
        "limitations": [x for x in report.limitations if not x.startswith(HOTEL_BUDGET_NOTES)],
        "hotels": [h.model_copy(update={"limitations": [x for x in h.limitations
                   if not x.startswith(_HOTEL_ALLOWANCE_NOTES)]}) for h in report.hotels],
    })


def guard_hotel_shortlist(report, ctx, items=()):
    """Keep named properties available for explicit questions and references,
    but mark budget conflicts before presentation or synthesis. Never substitute
    invented properties or infer family occupancy from a room quote.
    """
    if not ctx.constraints.total_budget or not getattr(report, "hotels", []):
        return report, False
    report = strip_hotel_budget_annotations(report)
    statuses = [hotel_budget_status(h, ctx, items) for h in report.hotels]
    hotels = []
    for h, status in zip(report.hotels, statuses):
        warning = hotel_budget_warning(h, ctx, items)
        # The renderer already emits the quote-based warning without a reserve;
        # add only the additional retained-estimate comparison here.
        extra = [warning] if warning and status in {"estimate_conflict", "may_exceed", "conditional_fit"} else []
        rationale = h.rationale
        # Do not discard a non-price rationale merely because a separate
        # sentence contains a price claim. Preserve the typed amenity facts.
        sentences = re.split(r"(?<=[.!?])\s+", rationale)
        rationale = " ".join(x for x in sentences if not _COST.search(x)
                             and not re.search(r"\b(?:whole|entire|total) trip fits?\b", x, re.I))
        if not rationale:
            rationale = "Consider the property details below; affordability depends on the quoted rate and total trip expenses."
        hotels.append(h.model_copy(update={"rationale": rationale,
            "limitations": list(dict.fromkeys([*extra, *h.limitations]))}))
    limits = list(report.limitations)
    if all(s in BLOCKED_HOTEL_BUDGET for s in statuses):
        limits.insert(0, "None of these quoted stays is a suitable budget recommendation. Look for lower-priced family rooms, lodges or nearby homestays; no cheaper property or rate has been confirmed.")
    elif not any(s == "conditional_fit" for s in statuses):
        limits.insert(0, "A stay within your total budget has not been established. Check family-room rates and leave room for transport, meals and activities.")
    else:
        limits.insert(0, "Accommodation allowances are estimates; no complete family price or availability is confirmed.")
    if any(s in BLOCKED_HOTEL_BUDGET for s in statuses) and not all(s in BLOCKED_HOTEL_BUDGET for s in statuses):
        limits.insert(0, "Options marked not a budget recommendation are shown only for reference.")
    # Keep specific named properties and their evidence, but don't allow a
    # model-authored price-fit conclusion to override the arithmetic.
    findings = [f for f in report.findings if not _COST.search(f.title + " " + f.detail)]
    return report.model_copy(update={"hotels": hotels, "findings": findings, "limitations": limits}), any(
        s in BLOCKED_HOTEL_BUDGET for s in statuses)


_ACCOMMODATION_NOTE = "Accommodation estimate and earlier stays: "


def reconcile_itinerary_accommodation(report, ctx, hotel_report):
    """Distinguish a generic accommodation allocation from retained quotes.

    A reference to a resort is not a selection or a confirmed booking. Even a
    matching one-room amount cannot establish a full family-room total.
    """
    limits = [x for x in report.limitations if not x.startswith(_ACCOMMODATION_NOTE)]
    assessment = assess_costs(report.cost_items, ctx.constraints.total_budget)
    item = next((i for i in report.cost_items if i.category == "accommodation"), None)
    hotels = getattr(hotel_report, "hotels", [])
    if not assessment or not item or not hotels or not ctx.constraints.total_budget:
        return report.model_copy(update={"limitations": limits})
    from trip_planner.services.conversation import DATE_REFERENCE
    if DATE_REFERENCE in hotel_report.limitations:
        note = "Earlier hotel prices are reference only for your dates; the accommodation allocation is not a current quote for those properties."
    else:
        nights = trip_nights(ctx)
        # A name in the actual day plan is not a booking, but if the plan
        # explicitly includes that property its quote must not be masked by
        # cheaper quotes for different properties.
        day_text = " ".join(" ".join([d.title, *d.activities, d.transport_notes or ""])
                            for d in report.days).casefold()
        named = [h for h in hotels if re.search(r"(?<!\w)" + re.escape(h.name.casefold()) + r"(?!\w)", day_text)]
        relevant = named or hotels
        comparable = [h.estimated_nightly_price.amount * nights for h in relevant
                      if nights and nights > 0 and h.estimated_nightly_price
                      and h.price_evidence_ids and hotel_rate_unit(h.price_basis) == "room"
                      and h.estimated_nightly_price.currency == assessment.currency]
        if len(comparable) == len(relevant) and all(amount > item.maximum.amount for amount in comparable):
            note = ("The named stay in this day plan has a one-room quote above this accommodation estimate. "
                    "The estimate is a target for a cheaper stay, not the cost of the named property."
                    if named else "Every retained one-room quote exceeds this accommodation estimate. It is a target for a different, cheaper stay, not the cost of the shortlisted properties.")
        elif all(hotel_budget_status(h, ctx, report.cost_items) in BLOCKED_HOTEL_BUDGET for h in relevant):
            note = "None of the retained quotes establishes a stay at this accommodation estimate. Treat it as a target for a cheaper alternative, not the cost of those properties."
        else:
            note = "This accommodation estimate is an illustrative whole-party allocation, not a confirmed family price for any shortlisted property. Check a matching family quote; a lower-priced alternative may be needed."
    return report.model_copy(update={"limitations": [*limits, _ACCOMMODATION_NOTE + note]})