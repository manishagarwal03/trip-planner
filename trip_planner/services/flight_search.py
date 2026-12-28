"""Date-specific fare comparison via FlightAPI; no booking, caching or LLM."""
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import re
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from trip_planner.config.settings import get_settings

BASE_URL = "https://api.flightapi.io"
MAX_BYTES = 20 * 1024 * 1024
CabinClass = Literal["Economy", "Premium_Economy", "Business", "First"]


class FlightSearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_to_upper=False, extra="forbid")
    origin: str = Field(pattern=r"^[A-Z]{3}$", description="Departure airport IATA code.")
    destination: str = Field(pattern=r"^[A-Z]{3}$", description="Arrival airport IATA code.")
    departure_date: date
    return_date: date | None = None
    adults: int = Field(default=1, ge=1, le=9)
    children: int = Field(default=0, ge=0, le=8)
    infants: int = Field(default=0, ge=0, le=8)
    cabin_class: CabinClass = "Economy"
    currency: str = Field(default="AED", pattern=r"^[A-Z]{3}$")
    nonstop_only: bool = False
    max_journey_minutes: int | None = Field(default=None, gt=0, le=2880)
    max_results: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def check_request(self):
        if self.origin == self.destination:
            raise ValueError("Airports must differ.")
        if self.departure_date <= date.today():
            raise ValueError("Departure must be a future date.")
        if self.return_date is not None and self.return_date < self.departure_date:
            raise ValueError("Return must not precede departure.")
        if self.infants > self.adults or self.adults + self.children + self.infants > 9:
            raise ValueError("At most nine travellers and one infant per adult.")
        return self


class FlightLeg(BaseModel):
    departure_local: datetime
    arrival_local: datetime
    duration_minutes: int = Field(gt=0)
    stops: int = Field(ge=0)
    flight_numbers: list[str]
    carriers: list[str]
    origin_airport: str | None = None
    destination_airport: str | None = None
    flight_mode_inferred: bool = False


class FlightOption(BaseModel):
    itinerary_id: str
    legs: list[FlightLeg]
    reported_price: Decimal = Field(gt=0, allow_inf_nan=False)
    price_updated_at: str | None = None


class FlightSearchResponse(BaseModel):
    status: Literal["ok", "no_results", "no_matching_results"]
    provider: Literal["flightapi"] = "flightapi"
    retrieved_at: datetime
    request: FlightSearchInput
    received_count: int
    invalid_count: int
    filtered_count: int
    matching_count: int
    options: list[FlightOption]
    limitations: list[str]


class FlightSearchError(RuntimeError):
    """Sanitized provider/response failure with a fixed diagnostic category."""
    def __init__(self, message, code="provider_error", http_status=None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


class _SchemaMismatch(ValueError):
    """Internally generated, safe diagnostic code."""


# Known field names only. No provider payload values, IDs, URLs or exception
# messages enter diagnostics. Record alternative spellings as well.
_SCHEMA_FIELDS = frozenset("""
itineraries legs segments places carriers agents id leg_ids legIds segment_ids
segmentIds origin_place_id destination_place_id originPlaceId destinationPlaceId
origin destination departure arrival departure_time arrival_time departureTime
arrivalTime duration duration_minutes durationInMinutes stop_count stopCount
stops stop_ids mode marketing_carrier_id operating_carrier_id marketing_flight_number
marketingFlightNumber pricing_options pricingOptions price amount last_updated
lastUpdated currency cheapest_price cheapestPrice total_price totalPrice score
pricing_options_count iata iata_code iataCode display_code displayCode name code type error errors
status data results
""".split())


def _shape(value):
    if not isinstance(value, dict):
        return {"type": type(value).__name__}
    return {
        "fields": {key: type(value[key]).__name__ for key in sorted(_SCHEMA_FIELDS)
                   if key in value},
        "other_field_count": sum(key not in _SCHEMA_FIELDS for key in value),
    }


def _response_shape(data):
    result = {"root": _shape(data)}
    if not isinstance(data, dict):
        return result
    for name in ("itineraries", "legs", "segments", "places", "carriers"):
        rows = data.get(name)
        entry = {"type": type(rows).__name__}
        if isinstance(rows, list):
            entry["count"] = len(rows)
            if rows:
                entry["first_item"] = _shape(rows[0])
        result[name] = entry
    rows = data.get("itineraries")
    if isinstance(rows, list) and rows and isinstance(rows[0], dict):
        pricing = rows[0].get("pricing_options")
        if isinstance(pricing, list) and pricing:
            result["first_pricing_option"] = _shape(pricing[0])
            if isinstance(pricing[0], dict):
                result["first_price"] = _shape(pricing[0].get("price"))
    modes = Counter()
    rows = data.get("segments")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or "mode" not in row:
                modes["missing"] += 1
            else:
                mode = row["mode"]
                if isinstance(mode, str) and mode in ("flight", "FLIGHT", "Flight",
                                                     "air", "AIR", "Air", "train", "bus"):
                    modes[mode] += 1
                else:
                    modes["other_" + type(mode).__name__] += 1
    result["segment_mode_counts"] = dict(modes)
    return result


def _rejection_reason(exc, stage):
    if isinstance(exc, _SchemaMismatch):
        return str(exc)  # All messages are static literals defined below.
    if isinstance(exc, ValidationError):
        # Never output Pydantic's input values or raw validation text.
        fields = sorted({field for error in exc.errors(include_input=False, include_context=False)
                         for field in error["loc"]
                         if isinstance(field, str) and field in _SCHEMA_FIELDS.union(
                             {"departure_local", "arrival_local", "duration_minutes", "stops",
                              "flight_numbers", "carriers", "origin_airport", "destination_airport",
                              "itinerary_id", "reported_price", "price_updated_at"})})
        return stage + ":validation:" + (",".join(fields) or "other")
    if isinstance(exc, KeyError):
        field = exc.args[0] if exc.args else None
        return stage + ":missing:" + (field if isinstance(field, str) and field in _SCHEMA_FIELDS
                                      else "reference_or_unknown_field")
    return stage + ":" + type(exc).__name__


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The provider requires a key in the path. Never forward it to redirects.
        return None


def _fetch(url: str):
    try:
        with build_opener(_NoRedirect()).open(
            Request(url, headers={"Accept": "application/json"}), timeout=30
        ) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise FlightSearchError("FlightAPI response exceeded the size limit.", "response_too_large")
        return json.loads(body, parse_float=Decimal)
    except HTTPError as exc:
        raise FlightSearchError(f"FlightAPI returned HTTP {exc.code}.", "http_error", exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise FlightSearchError("FlightAPI connection failed or timed out.", "connection_or_timeout") from None
    except (ValueError, UnicodeError):
        raise FlightSearchError("FlightAPI returned invalid JSON.", "invalid_json") from None


# Only compare fields that affect normalization, eligibility or presentation.
# Providers may repeat references with different unused metadata.
_REFERENCE_FIELDS = {
    "legs": ("origin_place_id", "destination_place_id", "departure", "arrival",
             "duration", "stop_count", "segment_ids"),
    "segments": ("origin_place_id", "destination_place_id", "mode",
                 "marketing_carrier_id", "operating_carrier_id", "marketing_flight_number"),
    "places": ("type", "iata", "iata_code", "iataCode", "display_code", "displayCode"),
    "carriers": ("name", "iata", "iata_code", "iataCode", "display_code", "displayCode"),
}


def _index(data, name, *, optional=False):
    """Deduplicate equivalent reference records; quarantine conflicting IDs."""
    rows = data.get(name, []) if optional else data[name]
    if not isinstance(rows, list):
        raise _SchemaMismatch(f"{name}_not_a_list")
    result, conflicts = {}, set()
    duplicates = malformed = 0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("id")) not in (int, str) or not str(row["id"]).strip():
            malformed += 1
            continue
        key = str(row["id"])
        if key in conflicts:
            continue
        if key not in result:
            result[key] = row
            continue
        previous = result[key]
        if all((field in row) == (field in previous) and row.get(field) == previous.get(field)
               for field in _REFERENCE_FIELDS[name]):
            duplicates += 1
        else:
            del result[key]
            conflicts.add(key)
    stats = {"received_count": len(rows), "indexed_count": len(result),
             "equivalent_duplicate_count": duplicates,
             "conflicting_id_count": len(conflicts), "malformed_count": malformed}
    return result, conflicts, stats


def _resolve_reference(index, conflicts, key, name):
    if str(key) in conflicts:
        raise _SchemaMismatch(f"conflicting_{name}_reference")
    return index[str(key)]


def _airport(places, place_id):
    place = places.get(str(place_id), {})
    # Display codes are accepted only for explicitly airport-type places.
    fields = ["iata", "iata_code", "iataCode"]
    if str(place.get("type", "")).casefold() in {"airport", "place_type_airport"}:
        fields += ["display_code", "displayCode"]
    for field in fields:
        code = place.get(field)
        if isinstance(code, str) and len(code) == 3 and code.isascii() and code.isalpha():
            return code.upper()
    return None


def _is_identified_flight(segment, carriers):
    """Missing mode is not proof of flight; require corroborating identifiers."""
    number = segment.get("marketing_flight_number")
    if type(number) is int:
        number = str(number)
    if not isinstance(number, str) or not re.fullmatch(r"[A-Za-z0-9]{1,8}", number) or not any(c.isdigit() for c in number):
        return False
    carrier = carriers.get(str(segment.get("marketing_carrier_id")))
    return isinstance(carrier, dict) and isinstance(carrier.get("name"), str) and bool(carrier["name"].strip())


def _normalize_leg(row, segments, places, carriers, conflicts):
    numbers, names = [], []
    linked = [_resolve_reference(segments, conflicts["segments"], key, "segment")
              for key in row["segment_ids"]]
    if not linked:
        raise _SchemaMismatch("segments_empty")
    mode_inferred = False
    for segment in linked:
        if any(str(segment[field]) in conflicts["places"]
               for field in ("origin_place_id", "destination_place_id")):
            raise _SchemaMismatch("conflicting_place_reference")
        if any(str(segment.get(field)) in conflicts["carriers"]
               for field in ("marketing_carrier_id", "operating_carrier_id")):
            raise _SchemaMismatch("conflicting_carrier_reference")
        if "mode" in segment:
            if segment["mode"] != "flight":
                raise _SchemaMismatch("segment_mode_not_flight")
        else:
            if not _is_identified_flight(segment, carriers):
                raise _SchemaMismatch("segment_mode_missing_unidentified_flight")
            # Reject explicitly identified surface transport places, even if
            # a marketing flight number exists (e.g. rail codeshares).
            for place_id in (segment["origin_place_id"], segment["destination_place_id"]):
                place_type = str(places.get(str(place_id), {}).get("type", "")).casefold()
                if place_type in {"rail", "train", "railway", "railway_station",
                                  "train_station", "bus", "bus_station", "coach",
                                  "ferry", "ferry_terminal", "place_type_train_station",
                                  "place_type_bus_station", "place_type_ferry_terminal"}:
                    raise _SchemaMismatch("segment_surface_transport_place")
            mode_inferred = True
    stop_count = row["stop_count"]
    if type(stop_count) is not int or stop_count < len(linked) - 1:
        raise _SchemaMismatch("inconsistent_stop_count")
    if (str(linked[0]["origin_place_id"]) != str(row["origin_place_id"])
            or str(linked[-1]["destination_place_id"]) != str(row["destination_place_id"])):
        raise _SchemaMismatch("segment_endpoint_mismatch")
    for left, right in zip(linked, linked[1:]):
        if str(left["destination_place_id"]) != str(right["origin_place_id"]):
            raise _SchemaMismatch("segment_discontinuity")
    for segment in linked:
        carrier = carriers.get(str(segment.get("marketing_carrier_id")), {})
        name = carrier.get("name")
        code = next((value.upper() for field in ("iata", "iata_code", "iataCode", "display_code", "displayCode")
                     if isinstance(value := carrier.get(field), str)
                     and re.fullmatch(r"[A-Za-z0-9]{2}", value)
                     and any(char.isalpha() for char in value)), "")
        number = segment.get("marketing_flight_number")
        if isinstance(name, str) and name not in names:
            names.append(name)
        if type(number) in (str, int):
            number = str(number)
            # The provider may already include the carrier prefix.
            numbers.append(code + number if code and re.fullmatch(r"\d{1,5}[A-Za-z]?", number)
                           else number)
    return FlightLeg(
        departure_local=row["departure"], arrival_local=row["arrival"],
        duration_minutes=row["duration"], stops=stop_count,
        flight_numbers=numbers, carriers=names,
        origin_airport=_airport(places, row["origin_place_id"]),
        destination_airport=_airport(places, row["destination_place_id"]),
        flight_mode_inferred=mode_inferred,
    )


def search_flights(params: FlightSearchInput, *, diagnostics: dict | None = None) -> FlightSearchResponse:
    """Perform exactly one request and locally filter/rank the returned itineraries."""
    # Revalidate even constructed model instances, before spending API credits.
    params = FlightSearchInput.model_validate(params.model_dump())
    try:
        key = get_settings().get_api_key("flightapi")
    except ValueError:
        raise FlightSearchError("FLIGHTAPI_API_KEY is not configured.", "missing_credentials") from None
    path = ["roundtrip" if params.return_date else "onewaytrip", key,
            params.origin, params.destination, params.departure_date.isoformat()]
    if params.return_date:
        path.append(params.return_date.isoformat())
    path.extend([str(params.adults), str(params.children), str(params.infants),
                 params.cabin_class, params.currency])
    # Match the documented path and example; no undocumented regional parameter.
    data = _fetch(BASE_URL + "/" + "/".join(quote(part, safe="") for part in path))
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics["schema"] = _response_shape(data)
    indexes, conflicts, index_stats = {}, {}, {}
    stage = "response"
    if diagnostics is not None:
        diagnostics["reference_indexes"] = index_stats
    try:
        if not isinstance(data, dict) or data.get("error") or data.get("errors"):
            raise _SchemaMismatch("provider_error_or_invalid_root")
        itineraries = data["itineraries"]
        if not isinstance(itineraries, list):
            raise _SchemaMismatch("itineraries_not_a_list")
        for name in ("legs", "segments", "places", "carriers"):
            stage = f"index_{name}"
            indexes[name], conflicts[name], index_stats[name] = _index(
                data, name, optional=not itineraries or name in {"places", "carriers"})
        legs, segments, places, carriers = (indexes[name] for name in ("legs", "segments", "places", "carriers"))
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        if diagnostics is not None:
            diagnostics["response_error"] = _rejection_reason(exc, stage)
        raise FlightSearchError("FlightAPI returned an unsupported response.", "unsupported_response") from None

    options = []
    invalid = filtered = inferred_itineraries = 0
    seen = set()
    rejection_counts = Counter()
    expected = [(params.origin, params.destination, params.departure_date)]
    if params.return_date:
        expected.append((params.destination, params.origin, params.return_date))
    for itinerary in itineraries:
        stage = "itinerary"
        try:
            itinerary_id = itinerary["id"]
            if not isinstance(itinerary_id, str) or not itinerary_id:
                raise _SchemaMismatch("itinerary_id_missing_or_invalid")
            if itinerary_id in seen:
                raise _SchemaMismatch("duplicate_itinerary")
            stage = "leg_or_segment"
            route = [_normalize_leg(_resolve_reference(legs, conflicts["legs"], key, "leg"),
                                    segments, places, carriers, conflicts)
                     for key in itinerary["leg_ids"]]
            if len(route) != len(expected):
                raise _SchemaMismatch("unexpected_leg_count")
            for leg, (origin, destination, day) in zip(route, expected):
                if leg.departure_local.date() != day:
                    raise _SchemaMismatch("departure_date_mismatch")
                if (leg.origin_airport and leg.origin_airport != origin) or (leg.destination_airport and leg.destination_airport != destination):
                    raise _SchemaMismatch("airport_code_mismatch")
            stage = "pricing"
            prices = []
            for pricing in itinerary["pricing_options"]:
                # Use an actual priced option, not an estimate from the LLM.
                price = pricing.get("price") or {}
                try:
                    amount = Decimal(str(price["amount"]))
                except (KeyError, ValueError, ArithmeticError):
                    continue
                if amount.is_finite() and amount > 0:
                    prices.append((amount, price.get("last_updated")))
            if not prices:
                raise _SchemaMismatch("missing_positive_price")
            amount, updated = min(prices, key=lambda item: item[0])
            stage = "option"
            option = FlightOption(itinerary_id=itinerary_id, legs=route,
                                  reported_price=amount, price_updated_at=updated)
            seen.add(itinerary_id)
        except (TypeError, ValueError, KeyError, AttributeError, ArithmeticError) as exc:
            if diagnostics is not None:
                rejection_counts[_rejection_reason(exc, stage)] += 1
            invalid += 1
            continue
        if any(leg.flight_mode_inferred for leg in route):
            inferred_itineraries += 1
        if any((params.nonstop_only and leg.stops != 0)
               or (params.max_journey_minutes is not None
                   and leg.duration_minutes > params.max_journey_minutes)
               for leg in route):
            filtered += 1
            continue
        options.append(option)
    if diagnostics is not None:
        diagnostics.update(received_count=len(itineraries), invalid_count=invalid,
                           filtered_count=filtered, matching_count=len(options),
                           rejection_counts=dict(rejection_counts),
                           inferred_mode_count=inferred_itineraries)
    if itineraries and invalid == len(itineraries):
        raise FlightSearchError("No returned itinerary could be validated; check provider schema.", "no_valid_itineraries")
    options.sort(key=lambda item: (item.reported_price, sum(leg.duration_minutes for leg in item.legs)))
    limitations = [
        "FlightAPI public-source fare snapshot, not a booking or guaranteed availability.",
        "Price is provider-reported for the requested search; verify currency, passenger total, taxes and baggage before purchase.",
        "Times are local to each airport. Duration is provider-reported elapsed journey time per direction, including connections.",
        "No matching result does not establish that a route does not exist.",
    ]
    if any(stats["equivalent_duplicate_count"] for stats in index_stats.values()):
        limitations.append("Equivalent duplicate provider references were consolidated.")
    if any(stats["conflicting_id_count"] or stats["malformed_count"] for stats in index_stats.values()):
        limitations.append("Conflicting provider references were quarantined and malformed records were skipped; some itineraries may be unavailable for validation.")
    if any(leg.flight_mode_inferred for item in options[:params.max_results] for leg in item.legs):
        limitations.append("Some segments omitted explicit transport mode. Flight mode was inferred from the flight number and matching marketing carrier; confirm with the airline.")
    if any(not leg.origin_airport or not leg.destination_airport for item in options for leg in item.legs):
        limitations.append("Some airport codes were absent from provider place references; those endpoints were not independently matched.")
    return FlightSearchResponse(
        status="ok" if options else ("no_matching_results" if itineraries else "no_results"),
        retrieved_at=datetime.now(timezone.utc), request=params, received_count=len(itineraries),
        invalid_count=invalid, filtered_count=filtered, matching_count=len(options),
        options=options[:params.max_results], limitations=limitations,
    )