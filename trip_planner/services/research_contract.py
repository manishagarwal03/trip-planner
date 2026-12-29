"""Small evidence contracts, not a second intent router.

Only check an already selected capability and explicit research requests.
No free-text model output can satisfy a requirement; usable evidence or a
validated empty provider response is required.
"""
import re

from trip_planner.models.conversation import Capability
from trip_planner.services.visa_authority import authority_domains, official_entry_source


TOOL_NAMES = {"route": "maps_experience_route", "places": "maps_experience_places",
              "flights": "flight_search", "search": "web_search", "extract": "web_extract"}
OUTCOMES = frozenset({"ok", "empty", "failed", "denied", "invalid_arguments", "not_attempted", "unavailable"})
FAILURE_CODES = frozenset({"provider_error", "http_error", "connection_or_timeout",
                           "invalid_json", "response_too_large", "unsupported_response",
                           "no_valid_itineraries", "missing_credentials", "invalid_arguments",
                           "invalid_response", "budget_or_disabled", "no_usable_evidence"})


def required_research(action, message):
    """Recognize narrow explicit requests, not generic travel intent."""
    action = Capability(action)
    text = message.casefold()
    req = []
    if action == Capability.DISCOVERY:
        return ("search",)
    if action == Capability.VISA:
        return ("search", "extract")
    if action == Capability.HOTEL and re.search(r"\b(?:current|live) place information\b", text):
        req.append("places")
    if action in {Capability.TRANSPORT, Capability.ITINERARY}:
        if re.search(r"\b(?:driving|drive|road) (?:time|duration|distance)\b", text):
            req.append("route")
        if re.search(r"\broad (?:restrictions|conditions|closures)\b", text):
            req.append("search")
        if (re.search(r"\blive\s+(?:round[- ]trip\s+|one[- ]way\s+)?flights?\b|\blive (?:flight|air) fares?\b", text)
                and not re.search(r"\b(?:no|without|skip|don't|do not)\b.{0,25}\blive\b|\bno flight search\b", text)):
            req.append("flights")
    return tuple(dict.fromkeys(req))


def _usable(session, kind):
    if kind == "extract" and session.stage == "chat_visa":
        return any(e.kind == "extract" and official_entry_source(e.url, session.visa_country)
                   for e in session.evidence.values())
    return any(e.kind == ("maps" if kind == "route" else kind) for e in session.evidence.values())


def outcome(session, kind):
    live = session.live
    if session.stage == "chat_visa" and kind in {"search", "extract"} and not authority_domains(session.visa_country):
        return "unavailable"
    if _usable(session, kind):
        return "ok"
    if kind in {"route", "places", "flights"}:
        if not live:
            return "unavailable"
        if live.outcomes[kind]:
            return live.outcomes[kind][-1]
        return "not_attempted" if kind in live.limits and kind in live.shared.available_tools() else "unavailable"
    events = [event for event in session.web_tool_events if event["tool"] == kind]
    if events:
        return events[-1]["outcome"]
    if session.calls[kind] or session.denied[kind]:
        return "failed" if session.failures[kind] else "denied" if session.denied[kind] else "empty"
    return "not_attempted" if getattr(session.budget, f"{kind}_calls", 0) else "unavailable"


def evaluate(session, required):
    return {kind: outcome(session, kind) for kind in required}


def retryable(session, outcomes):
    # Never rerun a Crew which already received restricted live content.
    # Never retry a failed/denied/empty provider lookup. Reuse original budget.
    if session.live and session.live.used:
        return ()
    if any(status not in {"ok", "not_attempted"} for status in outcomes.values()):
        return ()
    return tuple(k for k, status in outcomes.items() if status == "not_attempted")


def guidance(outcomes):
    items = []
    for kind, status in outcomes.items():
        if status == "ok":
            continue
        if status == "empty":
            items.append(f"{TOOL_NAMES[kind]} returned no usable matches; this does not establish that none exist.")
        else:
            items.append(f"{TOOL_NAMES[kind]} research was not completed ({status.replace('_', ' ')}).")
    return " ".join(items)


def instructions(required):
    if not required:
        return ""
    return ("\nRESEARCH COMPLETION CONTRACT: The latest request requires "
            + ", ".join(TOOL_NAMES[k] for k in required)
            + ". Use available required tools before the Final Answer; these are not optional. "
              "Use only grounded parameters; do not spend credits on guesses. "
              "If unavailable, failed, or empty, explicitly state the limitation. "
              "Do not substitute model knowledge for required evidence.")