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


def hotel_budget_findings(hotels, ctx):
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
            if nights is not None and nights > 0:
                stay = rate.amount * nights
                detail += f" At that quoted rate, {nights} nights cost {_money(rate.currency, stay)} for the quoted rate unit."
                if budget and budget.currency == rate.currency:
                    remaining = budget.amount - stay
                    if remaining < 0:
                        detail += " Accommodation alone would exceed the trip budget at this rate."
                    elif remaining == 0:
                        detail += " Accommodation alone would use the entire trip budget at this rate."
                    else:
                        detail += f" That leaves {_money(rate.currency, remaining)} for all other costs, before any extra room or child charges."
                elif budget:
                    detail += " The price and budget currencies differ; no budget comparison is made."
            elif nights is None:
                detail += " Trip nights are not established."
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
    if len(available) >= 2 and len({h.estimated_nightly_price.currency for h in available}) == 1:
        cheapest = min(available, key=lambda h: h.estimated_nightly_price.amount)
        if sum(h.estimated_nightly_price.amount == cheapest.estimated_nightly_price.amount for h in available) == 1:
            note = f"{cheapest.name} has the lowest reported nightly rate among the priced options; it is a candidate to check first, not a confirmed best-value choice. "
    result.append(Finding(title="Overall value", detail=note + "A full-trip budget fit and definitive best-value ranking cannot be confirmed from nightly rates alone. Compare like-for-like family-room quotes and non-accommodation costs."))
    return result


def safe_hotel_comparison(report, retained_hotels, ctx):
    """Do not accept a prose affordability ranking in place of actual rates."""
    by_name = {h.name.casefold().strip(): h for h in report.hotels}
    hotels = []
    for h in retained_hotels:
        current = by_name.get(h.name.casefold().strip())
        hotels.append(current if current and current.estimated_nightly_price is not None else h)
    return report.model_copy(update={"hotels": hotels, "findings": hotel_budget_findings(hotels, ctx)})