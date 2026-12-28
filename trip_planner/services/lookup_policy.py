"""Validate the Concierge's tool proposal, not its natural-language intent."""
import json
import math
import re

from pydantic import ValidationError

from trip_planner.models.conversation import Capability, ConversationState, RouterDecision
from trip_planner.services.direct_lookup import Lookup
from trip_planner.services.flight_search import FlightSearchInput
from trip_planner.services.maps_places import MapsPlacesInput
from trip_planner.services.maps_route import MapsRouteInput
from trip_planner.services.maps_route_matrix import MapsRouteMatrixInput
from trip_planner.services.candidate_validation import normalize_country
from trip_planner.services.conversation_policy import excluded_keys


class LookupClarification(ValueError):
    """Safe question/message to show the traveller; never raw model arguments."""


def _norm(text):
    return " ".join(str(text).casefold().split())


def _mentioned(value, text):
    return bool(value and re.search(r"(?<!\w)" + re.escape(_norm(value)) + r"(?!\w)", _norm(text)))


def flight_prerequisites_present(conversation: ConversationState, message: str) -> bool:
    """Necessary conditions only, not intent detection or flight authorization.

    The flight validator requires confirmed passenger counts and either a
    confirmed start date or an explicit ISO date in user-authored text.
    A positive result does not authorize any tool call.
    """
    ctx = conversation.context
    party = ctx.travellers
    if party is None or party.adults is None or party.children_count is None:
        return False
    if ctx.start_date is not None:
        return True
    user_text = " ".join([message] + [m.text for m in conversation.history if m.role == "user"])
    return bool(re.search(r"(?<!\w)\d{4}-\d{2}-\d{2}(?!\w)", user_text))


def validate_lookup(proposal: RouterDecision, conversation: ConversationState,
                    message: str, available: list[str]) -> Lookup:
    """Only allow one known typed tool, with a current quoted request.

    Context and prior user messages may supply confirmed public parameters.
    Assistant responses and provider results are deliberately not sources.
    """
    if proposal.execution_type != "tool" or not proposal.intent_quote or _norm(proposal.intent_quote) not in _norm(message):
        raise LookupClarification("Could you specify the live lookup you would like?")
    if proposal.tool_name not in available:
        raise LookupClarification("That live lookup is not available within the current session's budget.")
    try:
        args = json.loads(proposal.tool_arguments)
    except (TypeError, ValueError):
        raise LookupClarification("Could you clarify the lookup details?") from None
    if not isinstance(args, dict):
        raise LookupClarification("Could you clarify the lookup details?")
    ctx = conversation.context
    user_text = " ".join([message] + [m.text for m in conversation.history if m.role == "user"])
    known = " ".join(str(x) for x in (ctx.origin, ctx.destination, ctx.destination_country, ctx.base_city,
                                     *ctx.places_of_interest) if x)
    public_context = user_text + " " + known

    def public_place(value):
        # Comma-separated city/country qualification is allowed only from
        # confirmed context or the user's own wording.
        if not isinstance(value, str) or not value.strip(" ,") or not all(
                _mentioned(part.strip(), public_context) for part in value.split(",") if part.strip()):
            raise LookupClarification("Which public location (including city or country) should I use?")

    expected = {"route": Capability.TRANSPORT, "flights": Capability.TRANSPORT,
                "matrix": Capability.ITINERARY}
    kind = proposal.tool_name
    if kind not in {"route", "flights", "matrix", "places"}:
        raise LookupClarification("That lookup is not supported.")
    if kind == "places":
        if len(proposal.actions) != 1 or proposal.actions[0] not in {Capability.HOTEL, Capability.ITINERARY}:
            raise LookupClarification("Would you like accommodation or places to visit?")
        action = proposal.actions[0]
    else:
        action = expected[kind]
        if proposal.actions != [action]:
            raise LookupClarification("Please specify one live lookup at a time.")
    try:
        if kind == "places":
            location = args.pop("location", None)
            public_place(location)
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                raise LookupClarification("What kind of place should I search for?")
            # The location has already been independently grounded above.
            # Query is a search description, not a second location authority.
            # Do not require a byte-for-byte city/country substring.
            parts = [p.strip() for p in location.split(",") if p.strip()]
            if not all(_mentioned(part, query) for part in parts):
                args["query"] = f"{query.strip()} in {location.strip()}"
            params = MapsPlacesInput(**args)
        elif kind == "route":
            params = MapsRouteInput(**args)
            public_place(params.origin)
            public_place(params.destination)
        elif kind == "matrix":
            params = MapsRouteMatrixInput(**args)
            if len(params.origins) < 2:
                raise LookupClarification("Which two or more public places should I compare?")
            for place in params.origins + (params.destinations or []):
                public_place(place)
        else:
            trip_type = args.pop("trip_type", None)
            if trip_type not in {"round_trip", "one_way"}:
                raise LookupClarification("Is this a one-way or round-trip flight search?")
            if not all(k in args for k in ("origin", "destination", "departure_date", "adults", "children")):
                raise LookupClarification("Please confirm airport codes, travel dates, and adult and child counts.")
            if (trip_type == "round_trip") != bool(args.get("return_date")):
                raise LookupClarification("Please confirm the return date or that this is one-way.")
            if any(not _mentioned(args.get(k), user_text) for k in ("origin", "destination")):
                raise LookupClarification("Please confirm the departure and arrival IATA airport codes.")
            start = str(args["departure_date"])
            end = args.get("return_date")
            if ctx.start_date:
                if start != ctx.start_date.isoformat():
                    raise LookupClarification("Please confirm the changed departure date before searching.")
            elif not _mentioned(start, user_text):
                raise LookupClarification("Please confirm the departure date (YYYY-MM-DD).")
            if ctx.return_date:
                if str(end) != ctx.return_date.isoformat():
                    raise LookupClarification("Please confirm the changed return date or one-way trip before searching.")
            elif end and not _mentioned(end, user_text):
                raise LookupClarification("Please confirm the return date (YYYY-MM-DD).")
            # The existing context validator checks grounded passenger updates.
            if (ctx.travellers is None or ctx.travellers.adults is None
                    or ctx.travellers.children_count is None
                    or args["adults"] != ctx.travellers.adults
                    or args["children"] != ctx.travellers.children_count):
                raise LookupClarification("Please confirm the number of adults and children for this search.")
            if args.get("infants", 0):
                raise LookupClarification("Infant fares need explicit passenger details; please use the dedicated flight lookup command.")
            if ctx.destination_country and normalize_country(ctx.destination_country) in excluded_keys(ctx.constraints.excluded_countries):
                raise LookupClarification("The selected destination is excluded by your trip constraints.")
            if ctx.constraints.direct_flights_only:
                args["nonstop_only"] = True
            if ctx.constraints.max_flight_hours is not None:
                limit = math.floor(ctx.constraints.max_flight_hours * 60)
                requested = args.get("max_journey_minutes")
                args["max_journey_minutes"] = limit if requested is None else min(requested, limit)
            args["max_results"] = min(args.get("max_results", 3), 3)
            params = FlightSearchInput(**args)
    except LookupClarification:
        raise
    except (ValidationError, TypeError, ValueError, OverflowError):
        raise LookupClarification("Some lookup details are missing or invalid. Please confirm the dates, locations and other required parameters.") from None
    return Lookup(kind, params, action)