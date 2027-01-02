"""Conservative reuse of explicitly recorded on-property activities.

This is a completeness gate, not a claim that an activity is open, included,
on-site, or suitable for every age. Insufficient information triggers focused
research in the existing hotel specialist.
"""
import re

from trip_planner.services.candidate_validation import normalize_text

_ACTIVITY = re.compile(
    r"\b(?:swim(?:ming)?(?: pool)?|pool|playground|play area|kids? club|children'?s club|"
    r"nature walks?|plantation walks?|guided walks?|birdwatching|bird watching|"
    r"cycling|bicycl(?:e|ing)|campfires?|bonfires?|indoor games?|outdoor games?|"
    r"board games?|games?|table tennis|badminton|mini golf|archery|craft workshops?|"
    r"cooking classes?|boat rides?|safaris?|wildlife viewing|trekking|hiking)\b", re.I)
_EXCLUDE = re.compile(r"\b(?:nearby|off[- ]site|outside (?:the |this )?(?:resort|hotel|property)|"
                      r"no|not (?:available|offered)|unavailable|closed|"
                      r"pool view|poolside dining|private plunge pool view)\b", re.I)


def activity_amenities(hotel):
    """Only positive, explicitly activity-like entries; never infer from name."""
    if not hotel.evidence_ids:
        return []
    return list(dict.fromkeys(a for a in hotel.amenities
                             if _ACTIVITY.search(a) and not _EXCLUDE.search(a)))[:8]


def has_retained_activities(hotel, report, evidence):
    from trip_planner.services.conversation import DATE_REFERENCE
    verified_ids = {e.evidence_id for e in evidence if e.kind in {"search", "extract"}}
    return (DATE_REFERENCE not in report.limitations
            and bool(set(hotel.evidence_ids) & verified_ids)
            and len(activity_amenities(hotel)) >= 2)


def scoped_activity_hotel(report, name, session):
    """No substitute property, generic destination activities, or stale facts."""
    from trip_planner.models.hotel import HotelResearchReport
    if not isinstance(report, HotelResearchReport) or report.recommended_areas:
        raise ValueError("Expected focused property research")
    if any(normalize_text(h.name) != normalize_text(name) for h in report.hotels) or len(report.hotels) > 1:
        raise ValueError("Focused research introduced different property")
    if not report.hotels:
        return None
    hotel = report.hotels[0]
    if not session.valid_ids(hotel.evidence_ids, {"search", "extract"}):
        return None
    return hotel