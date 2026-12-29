"""Transient specialist lookups. No CrewAI dependency; share the direct budget."""
from collections import Counter, defaultdict
from time import perf_counter
from dataclasses import dataclass
import json
import os
import re
from threading import Lock

from pydantic import ValidationError

from trip_planner.models.conversation import Capability, RouterDecision
from trip_planner.services.direct_lookup import _render_flights
from trip_planner.services.research_contract import FAILURE_CODES
from trip_planner.services.flight_search import FlightSearchError, search_flights
from trip_planner.services.lookup_policy import LookupClarification, validate_lookup, _mentioned, flight_prerequisites_present
from trip_planner.services.maps_experience_route import compute_experience_route, MapsExperienceRouteError
from trip_planner.services.maps_places import MapsPlacesInput, MapsPlacesError, search_places
from trip_planner.services.maps_route import MapsRouteInput

# Scope belongs to the task, not an agent identity. Reuse the same adapters.
CEILINGS = {
    Capability.DISCOVERY: {"route": 1, "flights": 1},
    Capability.TRANSPORT: {"route": 2, "flights": 1},
    Capability.HOTEL: {"places": 1, "route": 1},
    Capability.ITINERARY: {"places": 2, "route": 2, "flights": 1},
}


@dataclass(frozen=True)
class LiveToolPolicy:
    maps: bool = False
    flights: bool = False
    no_model_training_confirmed: bool = False
    paid_flight_subscription_confirmed: bool = False
    current_message_routes_only: bool = False

    def __post_init__(self):
        if self.current_message_routes_only and self.flights:
            raise ValueError("Current-message route research cannot use flight lookups.")
        if self.enabled and not self.no_model_training_confirmed:
            raise ValueError("Confirm model no-training/no-improvement settings before enabling live agent tools.")
        if self.enabled and os.getenv("CREWAI_TRACING_ENABLED", "").strip().lower() in {"true", "1", "yes", "on"}:
            raise ValueError("Disable CrewAI tracing for live agent tools pending data-handling review.")
        if self.flights and not self.paid_flight_subscription_confirmed:
            raise ValueError("Confirm active FlightAPI paid subscription.")

    @property
    def enabled(self):
        return self.maps or self.flights


def _error(message):
    return {"status": "error", "error": message}


def _public(value):
    # A narrow defensive check, not a claim of complete PII detection.
    if not isinstance(value, str) or not value.strip() or re.search(
        r"@|https?://|\b(?:passport|emirates id|api.key|password|my home|home address)\b|\b\d{7,}\b",
        value, re.I):
        raise ValueError("Use public place names only.")


class LiveResearchSession:
    def __init__(self, research, shared, policy, action, conversation, message, *, narrow_exposure=False):
        self.research = research
        self.shared = shared
        self.policy = policy
        self.conversation = conversation
        self.message = message
        self.limits = {k: v for k, v in CEILINGS.get(action, {}).items()
                       if (policy.flights if k == "flights" else policy.maps)
                       and k in shared.available_tools()
                       and (not policy.current_message_routes_only or
                            (action == Capability.TRANSPORT and k == "route"))}
        self.flight_schema_omitted = bool(narrow_exposure and "flights" in self.limits
                                          and not flight_prerequisites_present(conversation, message))
        if self.flight_schema_omitted:
            self.limits.pop("flights")
        self.calls = Counter()
        self.denied = Counter()
        self.failures = Counter()
        self.outcomes = defaultdict(list)
        self.events = []
        self.sources = []
        self.displays = []
        # Set before the request. Even a failed lookup may have entered the model.
        self.used = False
        self._lock = Lock()

    def _reserve(self, kind):
        with self._lock:
            if ((self.research.recovery_allowed is not None and (kind not in self.research.recovery_allowed or self.research.recovery_calls[kind]))
                    or self.calls[kind] >= self.limits.get(kind, 0) or not self.shared.reserve(kind)):
                self.denied[kind] += 1
                self._event(kind, "denied", code="budget_or_disabled")
                return False
            self.calls[kind] += 1
            if self.research.recovery_allowed is not None:
                self.research.recovery_calls[kind] += 1
            self.used = True
            return True

    def _event(self, kind, status, *, started=None, code=None, http_status=None):
        self.outcomes[kind].append(status)
        event = {"tool": kind, "outcome": status,
                 "provider_elapsed_seconds": round(perf_counter() - started, 3) if started is not None else 0.0}
        if code in FAILURE_CODES:
            event["code"] = code
        if isinstance(http_status, int) and 100 <= http_status <= 599:
            event["http_status"] = http_status
        self.events.append(event)

    def _fail(self, kind, message, *, started=None, code="invalid_arguments", http_status=None):
        self.failures[kind] += 1
        self._event(kind, "failed" if started is not None else "invalid_arguments",
                    started=started, code=code, http_status=http_status)
        return _error(message)

    def places(self, query, max_results=3):
        try:
            _public(query)
            p = MapsPlacesInput(query=query, max_results=max_results)
        except (ValueError, ValidationError):
            return self._fail("places", "Invalid public place query.")
        if not self._reserve("places"):
            return _error("Place search budget exhausted or disabled.")
        started = perf_counter()
        try:
            result = search_places(p.query, p.max_results)
        except (MapsPlacesError, ValidationError) as exc:
            return self._fail("places", "Place search unavailable.", started=started,
                code=getattr(exc, "code", "invalid_response"), http_status=getattr(exc, "http_status", None))
        data = result.model_dump(mode="json")
        self._event("places", "ok" if data["sources"] else "empty", started=started)
        # Keep the complete summary and its matching source indices together.
        for source in data["sources"]:
            ref = self.research._add("places", data, {"url": source["place_url"], "title": source["attribution"]})
            source["evidence_id"] = ref
            self.sources.append(f"- [{ref}] Google Maps — {source['attribution']}: {source['place_url']}")
            if source.get("attribution_url"):
                self.sources.append(f"  Attribution: {source['attribution_url']}")
            if source.get("reviews_url"):
                self.sources.append(f"  Reviews: {source['reviews_url']}")
        return data

    def route(self, origin, destination, travel_mode="DRIVE"):
        try:
            _public(origin)
            _public(destination)
            p = MapsRouteInput(origin=origin, destination=destination, travel_mode=travel_mode)
            if self.policy.current_message_routes_only:
                parts = [[part.strip() for part in value.split(",") if part.strip()]
                         for value in (p.origin, p.destination)]
                if not all(group and all(_mentioned(part, self.message) for part in group)
                           for group in parts):
                    return self._fail("route", "Please confirm both public route endpoints in the current request.")
        except (ValueError, ValidationError):
            return self._fail("route", "Invalid public route locations.")
        if not self._reserve("route"):
            return _error("Route budget exhausted or disabled.")
        started = perf_counter()
        try:
            result = compute_experience_route(p.origin, p.destination, p.travel_mode)
        except (MapsExperienceRouteError, ValidationError) as exc:
            return self._fail("route", "Maps Experience route unavailable.", started=started,
                code=getattr(exc, "code", "invalid_response"), http_status=getattr(exc, "http_status", None))
        data = self.research.record("maps", result.model_dump(mode="json"))
        self._event("route", "ok" if data.get("evidence_id") else "empty", started=started)
        if result.status == "ok" and data.get("evidence_id"):
            ref = data["evidence_id"]
            self.sources.append(f"- [{ref}] Google Maps — {result.attribution}: "
                                f"{result.attribution_url or result.request_link}")
            if result.attribution_url:
                self.sources.append(f"  Route request: {result.request_link}")
            self.sources.extend(f"  {warning}" for warning in result.warnings)
        return data

    def explicit_flight_arguments(self):
        """Narrow unambiguous case only; no inferred IATA, dates, or party.
        Other requests retain the agent's existing validated tool path.
        """
        if "flights" not in self.limits:
            return None
        ctx = self.conversation.context
        party = ctx.travellers
        msg = self.message
        # Only explicitly directed airport-code pairs, not arbitrary capitalized words.
        pairs = re.findall(r"\bfrom\s+([A-Z]{3})\s+to\s+([A-Z]{3})\b", msg)
        if len(pairs) != 1 or not ctx.start_date or not party:
            return None
        if party.adults is None or party.children_count is None or not _mentioned(ctx.start_date.isoformat(), msg):
            return None
        if not re.search(r"\b(?:round[- ]trip|one[- ]way)\b", msg, re.I):
            return None
        # Avoid prefetch for requests with additional fare preferences not parsed here.
        if re.search(r"\b(?:infants?|business|first class|premium|USD|EUR|GBP|INR|currency|multi.city)\b", msg, re.I):
            return None
        if ctx.return_date and _mentioned(ctx.return_date.isoformat(), msg) and re.search(r"\bround[- ]trip\b", msg, re.I):
            trip_type = "round_trip"
        elif not ctx.return_date and re.search(r"\bone[- ]way\b", msg, re.I):
            trip_type = "one_way"
        else:
            return None
        origin, destination = pairs[0]
        return dict(origin=origin, destination=destination,
                    departure_date=ctx.start_date.isoformat(),
                    return_date=ctx.return_date.isoformat() if ctx.return_date else None,
                    trip_type=trip_type, adults=party.adults, children=party.children_count,
                    max_results=3)

    def flights(self, args):
        # Same strict validation as the direct lookup, including grounded dates,
        # passenger counts, airport codes and stored flight constraints.
        proposal = RouterDecision(execution_type="tool", tool_name="flights",
            tool_arguments=json.dumps(args, default=str), intent_quote=self.message,
            actions=[Capability.TRANSPORT], response_mode="direct_render")
        try:
            request = validate_lookup(proposal, self.conversation, self.message,
                                      ["flights"] if self.policy.flights else [])
        except (LookupClarification, ValidationError, ValueError):
            return self._fail("flights", "Confirm airport codes, dates, trip type and passenger counts before flight lookup.")
        # No invented one-way fares for an ambiguous round trip.
        if args.get("trip_type") == "one_way":
            user_text = " ".join([self.message] + [m.text for m in self.conversation.history if m.role == "user"])
            if not re.search(r"\bone[- ]way\b", user_text, re.I):
                return self._fail("flights", "Please confirm a one-way trip.")
        if not self._reserve("flights"):
            return _error("Flight budget exhausted or disabled.")
        started = perf_counter()
        try:
            result = search_flights(request.params)
        except (FlightSearchError, ValidationError) as exc:
            return self._fail("flights", "Flight search unavailable.", started=started,
                code=getattr(exc, "code", "invalid_response"),
                http_status=getattr(exc, "http_status", None))
        data = result.model_dump(mode="json")
        self._event("flights", "ok" if result.status == "ok" else "empty", started=started)
        if result.status == "ok":
            ref = self.research._add("flights", data, {"title": "FlightAPI fare snapshot"})
            data["evidence_id"] = ref
            self.sources.append(f"- [{ref}] FlightAPI fare snapshot, retrieved {result.retrieved_at.isoformat()}.")
        # Present original validated fare/time values even if model omits or rounds them.
        self.displays.append(_render_flights(result))
        return data

    def metrics(self):
        return {"agent_live_calls": dict(self.calls), "agent_live_denied": dict(self.denied),
                "agent_live_failures": dict(self.failures), "live_content_used": self.used,
                "live_tool_events": list(self.events), "flight_schema_omitted": self.flight_schema_omitted}

    def display(self, grounded_text):
        sections = [grounded_text]
        if self.sources:
            sections.append("Sources for this response:\n" + "\n".join(self.sources))
        sections.extend(self.displays)
        return "\n\n".join(sections)
