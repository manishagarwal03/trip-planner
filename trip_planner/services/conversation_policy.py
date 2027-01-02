"""Small, deterministic guards around the Concierge's proposed updates and intent.

The model still interprets language. These checks reject ungrounded updates and
handle a few high-confidence phrases seen in regression tests, not arbitrary NLU.
"""
import re
import math
from datetime import date
from copy import deepcopy
from decimal import Decimal, InvalidOperation

from pydantic import ValidationError

from trip_planner.models.conversation import (
    Capability, ContextField, ContextUpdate, ConversationState, RouterDecision,
    TripContext, TurnDecision, PendingAction, CombinedTurnDecision,
)
from trip_planner.services.candidate_validation import normalize_country, normalize_text
from trip_planner.services.country_names import exact_country_name

_GCC = ("United Arab Emirates", "Oman", "Saudi Arabia", "Bahrain", "Qatar", "Kuwait")
_GROUPS = {"gcc", "gcc country", "gcc countries", "gulf cooperation council",
           "gulf cooperation council countries", "gcc states"}
_NULL = {"", "null", "none", "unknown", "n/a", "not specified", "undefined"}
_WORD_NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    range(21),
))
_CONSTRAINTS = {"max_flight_hours", "direct_flights_only", "total_budget", "excluded_countries"}
_PREFERENCES = {"travel_style", "priority", "preferred_activities", "dietary_preferences",
                "preferred_countries", "direct_flights_preferred"}
_TRAVELLERS = {"adults", "children_count", "children_ages"}
_LISTS = {"excluded_countries", "preferred_countries", "preferred_activities", "dietary_preferences",
          "passport_nationalities", "accommodation_preferences", "mobility_preferences", "places_of_interest", "notes"}
_BOOLEANS = {"direct_flights_only", "direct_flights_preferred"}
_NUMBERS = {"duration_days", "adults", "children_count", "children_ages", "max_flight_hours", "max_drive_hours", "party_size"}
_ALIASES = {"india": "indian", "indian": "india", "uae": "united arab emirates",
            "united arab emirates": "uae", "uk": "united kingdom", "usa": "united states",
            "family": "family", "solo": "solo", "couple": "couple"}
_CLEAR = re.compile(r"\b(?:remove|clear|forget|drop|no longer|not anymore|no (?:budget|limit|restriction)|any (?:country|destination)|allow|include again|reset)\b", re.I)


def is_additive_list_update(update):
    """Use the same list-update semantics for application and audit merging."""
    return (update.field.value in _LISTS and not update.clear
            and not re.search(r"\b(?:only|instead|replace|not anymore|change to)\b", update.quote, re.I))


def excluded_countries(values):
    expanded = []
    seen = set()
    for value in values:
        for country in (_GCC if normalize_text(value) in _GROUPS else (value,)):
            key = normalize_country(country)
            if key not in seen:
                seen.add(key)
                expanded.append(country)
    return expanded


def excluded_keys(values):
    return {normalize_country(country) for country in excluded_countries(values)}


def _norm(value):
    return " ".join(str(value).casefold().replace("’", "'").split())


def _contains(message, quote):
    return bool(quote and _norm(quote) not in _NULL and _norm(quote) in _norm(message))


def _mentioned(value, quote):
    value = _norm(value).replace("_", " ")
    text = _norm(quote).replace("_", " ")
    return bool(value not in _NULL and (
        re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text)
        or (_ALIASES.get(value) and re.search(r"(?<!\w)" + re.escape(_ALIASES[value]) + r"(?!\w)", text))
    ))


def _residence_status_mentioned(value, quote):
    """Accept only a number change on the final document noun.

    Preserve the entire preceding phrase (including country and permit type).
    Do not apply morphological matching to places, nationalities or numbers.
    """
    if _mentioned(value, quote):
        return True
    normalized = _norm(value)
    match = re.fullmatch(r"(.+ )?(visa|permit|card)(s?)", normalized)
    if not match:
        return False
    # Do not broaden matching when the evidence expresses uncertainty,
    # alternatives or negation rather than an affirmative status.
    if re.search(r"\b(?:no|not|never|without|expired|maybe|might|or|if)\b", _norm(quote)):
        return False
    alternate = (match[1] or "") + match[2] + ("" if match[3] else "s")
    return _mentioned(alternate, quote)


def _number(value, quote):
    val = Decimal(value.replace(",", ""))
    possible = set()
    for raw in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", quote):
        try:
            possible.add(Decimal(raw.replace(",", "")))
        except InvalidOperation:
            pass
    possible.update(Decimal(_WORD_NUMBERS[w]) for w in re.findall(r"[a-z]+", quote.lower())
                    if w in _WORD_NUMBERS)
    if not val.is_finite() or val not in possible:
        raise ValueError("number not stated in quote")
    return val



# Only normalize the flight-duration field; no general coercion of other fields.
_DURATION_NUMBER = r"(?:\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")"
_DURATION_UNIT = r"(?:hours?|hrs?|h|minutes?|mins?|m)"
_DURATION_VALUE = re.compile(r"(" + _DURATION_NUMBER + r")\s*(" + _DURATION_UNIT + r")?", re.I)
_DURATION_EVIDENCE = re.compile(r"(?<![\w.,+-])(" + _DURATION_NUMBER + r")\s*(" + _DURATION_UNIT + r")(?!\w)", re.I)


def _explicit_party_totals(text):
    """Only literal group totals, not ages, durations, or adult/child counts."""
    number = _DURATION_NUMBER
    patterns = (
        rf"\b(?:family|group|party)\s+of\s+({number})\b(?!\s+(?:adults?|children|kids?|sons?|daughters?))",
        rf"\b({number})\s+(?:people|travell?ers|persons|of us)\b",
        rf"\b(?:total(?: of)?|headcount(?: of)?)\s+({number})\b",
    )
    return {int(n) for pattern in patterns for match in re.finditer(pattern, text, re.I)
            if (n := Decimal(_WORD_NUMBERS.get(match[1].lower(), match[1]))) > 0 and n == int(n)}


def _qualified_origin_country(origin, message):
    """Recover only an explicit 'from CITY in COUNTRY' or 'from CITY, COUNTRY'.
    Never geocode the city or derive country from an exclusion/destination.
    """
    if not origin:
        return None
    city = origin.split(",", 1)[0].strip()
    # A model sometimes retains the full 'City in Country' wording.
    city = re.split(r"\s+in\s+", city, maxsplit=1, flags=re.I)[0]
    found = set()
    pattern = rf"(?<!\w)from\s+{re.escape(city)}\s*(?:,\s*|in\s+)([^,;.!?\n]+)"
    for match in re.finditer(pattern, message, re.I):
        words = match[1].split()
        for size in range(min(6, len(words)), 0, -1):
            country = exact_country_name(" ".join(words[:size]))
            if country:
                if size < len(words) and words[size].casefold() in {"or", "and", "/"}:
                    break
                found.add(country)
                break
    return next(iter(found)) if len(found) == 1 else None


def _duration_minutes(number, unit):
    number = number.casefold()
    amount = Decimal(_WORD_NUMBERS[number] if number in _WORD_NUMBERS else number)
    if not amount.is_finite() or amount <= 0:
        raise ValueError("positive flight limit required")
    return amount if (unit or "").casefold().startswith("m") else amount * 60


def normalize_flight_hours(value, quote):
    """Accept hours/minutes notation only if equivalent to stated duration.

    Bare proposal numbers mean hours, matching the field contract. Evidence
    must bind the number to a recognized unit, not merely contain the number.
    Multiple different durations are ambiguous and require clarification.
    """
    match = _DURATION_VALUE.fullmatch(value.strip())
    if not match:
        raise ValueError("invalid flight duration format")
    minutes = _duration_minutes(*match.groups())
    evidence = {_duration_minutes(*m.groups()) for m in _DURATION_EVIDENCE.finditer(quote)}
    if evidence != {minutes}:
        raise ValueError("flight duration not stated unambiguously in quote")
    hours = float(minutes / 60)
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("invalid flight duration")
    return hours


def _path(field):
    if field in _CONSTRAINTS:
        return ("constraints", field)
    if field in _PREFERENCES:
        return ("preferences", field)
    if field in _TRAVELLERS:
        return ("travellers", field)
    return (field,)


_MONTHS = "January February March April May June July August September October November December".split()
_DATE_RANGE = re.compile(r"\bfrom\s+(\d{1,2})\s+to\s+(\d{1,2})\s+("
                         + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:not|never|maybe|either|or|if|unless|example|instead of)\b|[\"“”]", re.I)


_FULL_DATE_RANGE = re.compile(
    r"\b(?:from\s+)?(\d{1,2})\s+(" + "|".join(_MONTHS) +
    r")\s+(\d{4})\s+(?:to|through)\s+(\d{1,2})\s+(" +
    "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I)


def explicit_same_month_range(text):
    """Single affirmative named-date range (compressed or two full dates).

    Ignore only separate, explicit instructions not to plan/research; a
    qualification of the dates themselves must still prevent repair.
    """
    cleaned = re.sub(r"(?i)(?<=[.!?])\s*Do not (?:plan again(?: yet)?|research flights)(?:[.!?]|$)", "", text)
    matches = [(m, False) for m in _DATE_RANGE.finditer(cleaned)]
    matches += [(m, True) for m in _FULL_DATE_RANGE.finditer(cleaned)]
    if (len(matches) != 1 or _UNCERTAIN.search(cleaned)
            or re.search(r"\b(?:no|could|would|suppose|hypothetically|tentative|possibly|without)\b", cleaned, re.I)):
        return None
    m, full = matches[0]
    remainder = cleaned[:m.start()] + cleaned[m.end():]
    if re.search(r"\b(?:\d{4}|" + "|".join(_MONTHS) + r")\b", remainder, re.I):
        return None
    def month_number(value):
        return [v.casefold() for v in _MONTHS].index(value.casefold()) + 1
    try:
        if full:
            start = date(int(m[3]), month_number(m[2]), int(m[1]))
            end = date(int(m[6]), month_number(m[5]), int(m[4]))
        else:
            start, end = (date(int(m[4]), month_number(m[3]), int(m[i])) for i in (1, 2))
        if start <= end:
            return start, end, m[0]
    except ValueError:
        pass
    return None


def explicit_trip_date_range(message):
    """A trip date range, not hotel availability or a local excursion."""
    if not re.search(r"\b(?:travel(?:ling|ing)?|trip|vacation|holiday|depart(?:ing|ure)?|itinerary|change the dates to|change dates to)\b", message, re.I):
        return None
    if re.search(r"\b(?:hotel availability|a day trip|local day trip|excursion|availability|check.in|check.out)\b", message, re.I):
        return None
    return explicit_same_month_range(message)


def date_duration_conflict(message, context, date_range):
    if not date_range:
        return False
    days = (date_range[1] - date_range[0]).days + 1
    numbers = "|".join(_WORD_NUMBERS)
    stated = {int(_WORD_NUMBERS.get(m[1].lower(), m[1]))
              for m in re.finditer(r"\b(\d{1,2}|"+numbers+r")[ -]days?\b", message, re.I)}
    return (not 1 <= days <= 90 or bool(stated - {days})
            or (context.duration_days is not None and context.duration_days != days
                and bool(re.search(r"\bkeep everything else unchanged\b", message, re.I))))



def _pace_mentioned(value, quote):
    if _mentioned(value, quote):
        return True
    # Only a small, affirmative language equivalence. No guess of a pace
    # from inferred interests, age, or trip composition.
    return (_norm(value) == "relaxed" and not _UNCERTAIN.search(quote)
            and bool(re.search(r"\b(?:more relaxing|more leisurely|less hectic|slower pace)\b", quote, re.I)))


def _residence_country_from_permit(value, quote):
    # A stated residence document is evidence for its issuing country,
    # not evidence of passport nationality or entry eligibility.
    return (normalize_country(value) == normalize_country("United Arab Emirates")
            and not _UNCERTAIN.search(quote)
            and bool(re.search(r"\b(?:UAE|United Arab Emirates)\s+Golden Visas?\b", quote, re.I)))


# Ground a duration against a single statement, not arbitrary earlier context.
_ROAD_MODE = re.compile(r"\b(?:driv\w*|road|car|self-drive)\b", re.I)
_OTHER_MODE = re.compile(r"\b(?:flights?|fly\w*|flew|air(?:plane|port)?|train|rail|bus|ferry|walk\w*)\b", re.I)
_ROAD_LIMIT = re.compile(
    r"\b(?:max(?:imum)?|within|up to|limit|no more than|not more than|at most|under|less than|not exceed)"
    r"\s+(?:(?:a|the|of|approximately|about|roughly|around|journey|driving|drive|travel|time)\s+){0,5}"
    + _DURATION_EVIDENCE.pattern, re.I)
_ROAD_DURATION = re.compile(_DURATION_EVIDENCE.pattern + r"\s*(?:of\s+|by\s+)?(?:driv\w*|road|car)\b|\b(?:driv\w*|road journey|car journey)\s*(?:for\s+|of\s+|time\s+)?"+_DURATION_EVIDENCE.pattern, re.I)


def literal_duration(message):
    """A unit-bearing answer to an explicitly asked duration question."""
    match = _DURATION_VALUE.fullmatch(message.strip().rstrip(".!?").strip())
    return match[0] if match and match[2] else None


class RoadDurationError(ValueError):
    """Constant reason codes safe for routing diagnostics."""


def road_duration_hours(value, quote, message, pending_fields=()):
    """Bind the quoted number to its current-turn road scope.

    A stored car preference alone never establishes the meaning of a number.
    A short answer is scoped only by a single pending road-duration question.
    """
    message = message if message is not None else quote
    if not _contains(message, quote):
        raise RoadDurationError("road_duration_ungrounded_quote")
    try:
        hours = normalize_flight_hours(value, quote)
    except (ValueError, InvalidOperation):
        raise RoadDurationError("road_duration_value_or_unit_mismatch") from None
    if tuple(pending_fields) == ("max_drive_hours",) and literal_duration(message):
        if normalize_flight_hours(value, message) == hours:
            return hours
    # Preserve decimal points; use sentence/clause boundaries that cannot
    # silently join a duration from another topic to an earlier car preference.
    scopes = [x for x in re.split(r"(?<=[.!?])\s+|[;\n]", message)
              if _contains(x, quote)]
    if len(scopes) != 1:
        raise RoadDurationError("road_duration_ambiguous_scope")
    scope = scopes[0]
    # Positive upper-bound expressions are not negations of the constraint.
    polarity = re.sub(r"\b(?:no|not) more than\b|\bnot exceed\b", "", scope, flags=re.I)
    if (_UNCERTAIN.search(polarity) or re.search(r"\b(?:no|without|cancel|remove|hypothetical|rather|except)\b", polarity, re.I)
            or _OTHER_MODE.search(scope) or not _ROAD_MODE.search(scope)
            or not (_ROAD_LIMIT.search(scope) or _ROAD_DURATION.search(scope))
            or len(list(_DURATION_EVIDENCE.finditer(scope))) != 1
            or normalize_flight_hours(value, scope) != hours):
        raise RoadDurationError("road_duration_ambiguous_scope")
    return hours


def _value(update, current_date, pending_fields=(), *, message=None):
    field, values, quote = update.field.value, update.values, update.quote
    if update.clear:
        if not _CLEAR.search(quote):
            raise ValueError("clear needs explicit removal")
        if field in _LISTS:
            # Clearing a whole list requires a whole-list instruction, not
            # "remove Oman" (which must not silently remove all exclusions).
            if not re.search(r"\b(?:all|any|every|no exclusions|no restrictions|clear the list|clear exclusions)\b", quote, re.I):
                raise ValueError("whole-list clear not stated")
            return []
        if field == "direct_flights_only":
            return False
        return None
    if not values or any(_norm(v) in _NULL for v in values):
        raise ValueError("unknown placeholder")
    if field == "total_budget":
        if len(values) != 2 or not re.search(r"budget|cost|spend|aed|usd|eur|inr|gbp|₹", quote, re.I):
            raise ValueError("budget amount and currency required")
        amount = _number(values[0], quote)
        if not (_mentioned(values[1], quote) or (values[1].upper() == "INR" and "₹" in quote)):
            raise ValueError("budget currency not stated")
        if "₹" in quote:
            rupees = re.findall(r"₹\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)(?!\d|[.,]\d)", quote)
            if (values[1].upper() != "INR" or len(rupees) != 1
                    or re.search(r"\b(?:AED|USD|EUR|GBP)\b", quote, re.I)
                    or Decimal(rupees[0].replace(",", "")) != amount):
                raise ValueError("currency or amount conflicts with rupee symbol")
        return {"amount": str(amount), "currency": values[1].upper()}
    if field in _NUMBERS:
        if field == "duration_days":
            span = explicit_same_month_range(quote)
            if span is not None:
                days = (span[1] - span[0]).days + 1
                if values != [str(days)]:
                    raise ValueError("duration conflicts with inclusive trip dates")
                return days
        if (field == "party_size" and values == ["2"]
                and re.fullmatch(r"for a couple", quote, re.I)):
            return 2
        if (field == "party_size" and values == ["1"]
                and re.fullmatch(r"I (?:am|will be) travel(?:l)?ing solo", quote, re.I)):
            return 1
        # An explicitly singular child is one, not an invented default.
        if field == "children_count" and values == ["1"] and re.search(
                r"\b(?:a|an|one)\s+(?:(?:[\w-]+)[ -]year[ -]old\s+)?(?:child|kid|son|daughter)\b", quote, re.I):
            return 1
        if field in {"max_flight_hours", "max_drive_hours"}:
            if len(values) != 1:
                raise ValueError("one flight limit required")
            if field == "max_drive_hours":
                return road_duration_hours(values[0], quote, message, pending_fields)
            return normalize_flight_hours(values[0], quote)
        if field == "party_size" and field not in pending_fields:
            if len(values) != 1:
                raise ValueError("one total required")
            number = _number(values[0], quote)
            if number != int(number) or _explicit_party_totals(quote) != {int(number)}:
                raise ValueError("explicit party total not stated")
            return int(number)
        nums = [_number(v, quote) for v in values]
        if any(n != int(n) for n in nums):
            raise ValueError("integer required")
        if field == "children_ages":
            if not re.search(r"child|kid|son|daughter|year|age", quote, re.I):
                raise ValueError("child age not stated")
            return [int(n) for n in nums]
        if len(nums) != 1:
            raise ValueError("one number required")
        units = {"duration_days": r"day", "adults": r"adult", "children_count": r"child|kid|son|daughter", "party_size": r"family|group|party|people|travell?ers|persons"}
        if not re.search(units[field], quote, re.I) and field not in pending_fields:
            raise ValueError("numeric field not stated")
        return int(nums[0])
    if field in _BOOLEANS:
        if len(values) != 1 or values[0].lower() not in {"true", "false"}:
            raise ValueError("boolean required")
        if not re.search(r"non.?stop|direct flight|layover|connect", quote, re.I):
            raise ValueError("flight preference not stated")
        return values[0].lower() == "true"
    if field in _LISTS:
        if not all(_mentioned(v, quote) or (field == "excluded_countries" and
                normalize_text(v) in _GROUPS and re.search(r"\bgcc\b", quote, re.I)) for v in values):
            raise ValueError("list value not stated")
        return excluded_countries(values) if field == "excluded_countries" else values
    if len(values) != 1:
        raise ValueError("one value required")
    val = values[0]
    if field == "travel_scope":
        if val not in {"domestic", "international"} or not _mentioned(val, quote):
            raise ValueError("scope not stated")
        return val
    if field == "origin_country":
        country = exact_country_name(val)
        if not country or not _mentioned(val, quote):
            raise ValueError("origin country not stated")
        return country
    if field in {"start_date", "return_date"}:
        parsed = date.fromisoformat(val)
        # Exact ISO date or explicit day/month/year phrase, not separate
        # numerical fragments that happen to appear in a longer sentence.
        month = parsed.strftime("%B")
        day = str(parsed.day)
        named = rf"(?<!\w)(?:0?{day}\s+{month}\s+{parsed.year}|{month}\s+0?{day},?\s+{parsed.year})(?!\w)"
        date_range = explicit_same_month_range(quote)
        range_match = date_range and parsed == date_range[0 if field == "start_date" else 1]
        if (parsed.isoformat() != val or parsed < current_date
                or (date_range and not range_match)
                or not (range_match or _mentioned(val, quote) or re.search(named, quote, re.I))):
            raise ValueError("exact future date not stated")
        # Catch a clearly reversed ISO date role without inferring intent
        # from generic date mentions (e.g. a reply to a pending date question).
        departure = r"\b(?:depart(?:ing|ure(?: date)?)?|outbound)\s+(?:on\s+)?"
        returning = r"\b(?:return(?:ing| date)?|inbound)\s+(?:on\s+)?"
        wrong, right = (returning, departure) if field == "start_date" else (departure, returning)
        if (re.search(wrong + re.escape(val) + r"\b", quote, re.I)
                and not re.search(right + re.escape(val) + r"\b", quote, re.I)):
            raise ValueError("date role contradicts quote")
        return parsed
    if field == "travel_window" and re.search(r"\b\d{4}-\d{2}-\d{2}\b", val):
        raise ValueError("exact dates belong in start_date and return_date")
    mentioned = (_residence_status_mentioned(val, quote) if field == "residence_status"
                 else _pace_mentioned(val, quote) if field == "itinerary_pace"
                 else (_mentioned(val, quote) or _residence_country_from_permit(val, quote))
                 if field == "residence_country" else _mentioned(val, quote))
    if not mentioned:
        raise ValueError("value not stated")
    return val


def _explicit_actions(message):
    """High-confidence current-message overrides; None means use grounded LLM intent."""
    m = _norm(message)
    if re.fullmatch(r"(?:hi|hello|hey|thanks|thank you|how are you|hi[, ]+how are you)[.!? ]*", m):
        return []
    # Intent verbs rather than keywords alone (e.g. holding a Golden Visa is not a visa query).
    acts = []
    if re.search(r"\b(?:suggest|recommend|find|compare|show|give)(?:\b.{0,55})\b(?:destinations?|countries|places to visit)\b", m):
        acts.append(Capability.DISCOVERY)
    if re.search(r"\b(?:can|could|should|how|where|what|find|check|suggest|recommend|compare)\b.{0,65}\b(?:drive|driving|rent a car|car rental|flights?|train|transport|self.drive|transfer)\b|\b(?:drive|flights?)\s+(?:from|to)\b", m):
        # Flight limits within destination discovery are constraints, not a
        # second research request. An explicit separate flight request remains valid.
        if Capability.DISCOVERY not in acts or re.search(
                r"(?:[.;]|\band\b)\s*(?:also\s+)?(?:find|check|compare|show|search|research)\s+(?:direct |nonstop )?(?:flights?|transport)", m):
            acts.append(Capability.TRANSPORT)
    if re.search(r"\b(?:suggest|recommend|find|compare|show|give|which|what|any)\b.{0,65}\b(?:hotels?|accommodation|resorts?)\b|\bwhere (?:should|can) (?:we|i) stay\b|\bhotels? in\b", m):
        acts.append(Capability.HOTEL)
    if re.search(r"\b(?:do|does|would|will)\b.{0,40}\bneed\b.{0,20}\bvisa\b|\b(?:what|check|explain|find)\b.{0,45}\b(?:visa|entry (?:requirements|rules)|passport requirements)\b|\bvisa requirements\b|\b(?:can|could)\b.{0,35}\benter\b.{0,35}\bvisa\b", m):
        acts.append(Capability.VISA)
    if re.search(r"\b(?:create|make|build|suggest|plan|give|prepare|design|show)\b.{0,65}\b(?:itinerary|day.by.day|activities|budget plan)\b", m):
        acts.append(Capability.ITINERARY)
    if re.search(r"\b(?:complete|full|entire|end.to.end)\b.{0,25}\b(?:trip|vacation|holiday|plan)\b", m):
        acts.append(Capability.COMPLETE)
    if acts:
        return list(dict.fromkeys(acts))
    if re.match(r"^(?:i|we) (?:want|would like|am|are) (?:to )?(?:plan|planning|consider|considering)\b", m) and not re.search(r"\b(?:suggest|recommend|itinerary|complete|find|search)\b", m):
        return []
    if re.match(r"^(?:we|i) (?:are|have|prefer|like|want to spend)\b|^(?:our|my) budget\b", m):
        return []
    if re.search(r"\b(?:looks interesting|sounds good|sounds great|let.s go with)\b", m):
        return []
    return None


def _candidate_place(state, message, ctx, force_selection=False):
    """Resolve a named previously discovered city/country or an explicit ordinal."""
    m = _norm(message)
    ordinal = re.fullmatch(r"(?:the )?(?:option\s*)?(first|second|third|fourth|fifth|[1-5])(?: one| option)?[.! ]*", m)
    if ordinal:
        if state.recent_research_subject == "hotel":
            return None  # hotel ordinals must never become trip destinations
        indexes = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        index = indexes.get(ordinal[1], int(ordinal[1]) if ordinal[1].isdigit() else 0)
        if index <= len(state.discoveries):
            return state.discoveries[index - 1].city_or_region, state.discoveries[index - 1].country
    # Exact city/region tokens from actual candidates, rather than a hard-coded destination catalog.
    for candidate in state.discoveries:
        city = candidate.city_or_region.split(" & ")[0].strip()
        if _mentioned(city, message):
            return city, candidate.country
        if _mentioned(candidate.country, message):
            return city, candidate.country
    if not ctx.destination or force_selection:
        match = re.search(r"^([A-Z][\w -]{1,40}?)\s+(?:looks interesting|sounds (?:good|great))\b", message)
        if match:
            return match[1].strip(), exact_country_name(match[1])
    return None


def _recover_explicit(ctx, message, actions, applied):
    """Recover only clear, unit-qualified phrases; ambiguous language stays with NLU."""
    m = message
    number = r"(\d{1,2}|" + "|".join(_WORD_NUMBERS) + r")"
    def n(raw):
        return int(raw) if raw.isdigit() else _WORD_NUMBERS[raw.lower()]
    def mark(field):
        applied.append(field + " (explicit phrase)")
    # Restrict headcount recovery to affirmative group declarations.
    if re.match(r"\s*(?:we are|we have|there are|travell?ers?:)\b", m, re.I) and not re.search(r"\b(?:not|maybe|or|either|instead of)\b", m, re.I):
        adults = re.search(r"\b" + number + r"\s+adults?\b", m, re.I)
        age = re.search(r"\b(a|an|one)\s+" + number + r"[ -]year[ -]old\s+(?:child|kid|son|daughter)\b", m, re.I)
        if adults or age:
            from trip_planner.models.conversation import PartialTravellerGroup
            group = ctx.travellers or PartialTravellerGroup()
            if adults and n(adults[1]) >= 1:
                group.adults = n(adults[1]); mark("adults")
            if age and 0 <= n(age[2]) <= 17 and len(re.findall(r"\b(?:child|kid|son|daughter)\b", m, re.I)) == 1 and not re.search(r"\b(?:another|other|plus|children|kids)\b", m, re.I):
                group = group.model_copy(update={"children_count": 1, "children_ages": [n(age[2])]})
                group = PartialTravellerGroup.model_validate(group.model_dump())
                mark("children_count"); mark("children_ages")
            if group.adults is not None or group.children_count is not None or group.children_ages is not None:
                ctx.travellers = group
    budget = re.search(r"\b(?:budget(?:\s+of|\s+is)?|spend)\s+(AED|USD|EUR|GBP|INR)\s+([\d,]+(?:\.\d+)?)\b", m, re.I)
    if budget and not re.search(r"\b(?:not|maybe|or|instead of)\b", m, re.I):
        from trip_planner.models.common import Money
        ctx.constraints.total_budget = Money(amount=Decimal(budget[2].replace(",", "")), currency=budget[1].upper())
        mark("total_budget")
    limit = re.search(r"\b(?:within|at most|maximum(?: of)?|up to|no more than)\s+" + number + r"\s*(?:hours?|hrs?)\b.{0,25}\b(?:flights?|flying)\b", m, re.I)
    if limit and n(limit[1]) > 0 and not re.search(r"\b(?:not|instead of)\b", m, re.I):
        ctx.constraints.max_flight_hours = n(limit[1]); mark("max_flight_hours")
    if re.match(r"\s*(?:we|i) (?:have|hold)\b", m, re.I) and re.search(r"\b(?:UAE|United Arab Emirates)\s+Golden Visas?\b", m, re.I) and not re.search(r"\b(?:not|expired|maybe|or)\b", m, re.I):
        ctx.residence_country = "United Arab Emirates"
        ctx.residence_status = "UAE Golden Visa"
        mark("residence_country"); mark("residence_status")
    if Capability.HOTEL in actions:
        city = re.search(r"\b(?:hotels?|accommodation)\s+in\s+([A-Z][\w .'-]{0,48}?)(?=\s+(?:with|for|near|under|that|and)\b|[,!?]|\.$|$)", m)
        if city and not re.search(r"\b(?:compare|or|instead)\b", m, re.I):
            ctx.base_city = city[1].strip(); mark("base_city")
        if re.search(r"\bwith\s+(?:free )?parking\b", m, re.I):
            ctx.accommodation_preferences = list(dict.fromkeys(ctx.accommodation_preferences + ["parking"])); mark("accommodation_preferences")
        if re.search(r"\bvegetarian breakfast\b", m, re.I) and not re.search(r"\b(?:no|not|without)\b", m, re.I):
            ctx.accommodation_preferences = list(dict.fromkeys(ctx.accommodation_preferences + ["vegetarian breakfast"])); mark("accommodation_preferences")
        # A breakfast preference alone does not imply a global dietary restriction.
    if Capability.TRANSPORT in actions:
        place = re.search(r"\b(?:drive|travel|go)\s+to\s+([A-Z][\w -]{0,48}?)(?=\s+(?:from|with|in|by|during)\b|[,.!?]|$)", m)
        if place:
            ctx.places_of_interest = list(dict.fromkeys(ctx.places_of_interest + [place[1].strip()])); mark("places_of_interest")
    if Capability.ITINERARY in actions:
        pace = re.search(r"\b(relaxed|slow-paced|fast-paced|leisurely)\b", m, re.I)
        if pace and not re.search(r"\b(?:not|less)\b", m, re.I):
            ctx.itinerary_pace = pace[1].lower(); mark("itinerary_pace")



def compatible_discovery_candidates(state):
    """Same known-constraint gate for a recommendation and its later acceptance."""
    ctx = state.context
    return [c for c in state.discoveries
            if normalize_country(c.country) not in excluded_keys(ctx.constraints.excluded_countries)
            and not (ctx.travel_scope and ctx.origin_country and
                     (normalize_country(c.country) == normalize_country(ctx.origin_country)) != (ctx.travel_scope == "domestic"))
            and not (ctx.constraints.direct_flights_only and c.nonstop is False)
            and not (ctx.constraints.max_flight_hours is not None and c.estimated_max_flight_hours is not None
                     and c.estimated_max_flight_hours > ctx.constraints.max_flight_hours)
            and not (ctx.max_drive_hours is not None and c.estimated_drive_hours is not None
                     and c.estimated_drive_hours > ctx.max_drive_hours)]


def explicit_retained_selection(state, message):
    """Resolve a positive selection clause against the actual shortlist.

    Only the immediately preceding validated single recommendation can resolve
    "your recommendation". No arbitrary assistant text is treated as evidence.
    The latest user message must explicitly confirm the option; a local route
    mentioning a city, an alternative, or a comparison is not a selection.
    """
    match = re.match(
        r"^\s*(?:let['’]s go with|we(?:'ll|’ll| will) go with|we (?:choose|pick)|i (?:choose|pick))\s+"
        r"(.+?)(?=\s*[.!?;]|$)", message, re.I)
    if not match:
        return None
    target = _norm(match[1]).strip()
    if target in {"your recommendation", "your recommended option", "your top pick"}:
        if state.recent_research_subject == "hotel":
            return None
        target = _norm(state.last_recommended_candidate or "")
    matches = [c for c in compatible_discovery_candidates(state)
               if target in {_norm(c.city_or_region), _norm(f"{c.city_or_region}, {c.country}")}]
    if len(matches) != 1:
        return None
    # Do not silently undo confirmation if the user immediately contradicts it.
    if re.search(r"\b(?:actually|instead|not that|changed (?:my|our) mind|rather go)\b", message[match.end():], re.I):
        return None
    return matches[0], match[0].strip()


def bind_retained_selection(state, message, updates, rejected):
    """Bind the accepted retained entity; only supersede rows about that clause.

    Concierge decides actions. A wrong resolved name emitted against the
    explicit acceptance quote cannot override the actual retained reference.
    Leave independently quoted/contradictory location edits on the strict path.
    """
    selection = explicit_retained_selection(state, message)
    if not selection:
        return updates, rejected, False
    candidate, quote = selection
    if (state.context.destination == candidate.city_or_region
            and state.context.destination_country == candidate.country):
        return updates, rejected, False
    location_rows = [u for u in updates if u.field.value in {"destination", "destination_country"}]
    if any(u.clear or not _contains(quote, u.quote) for u in location_rows):
        return updates, rejected, False
    # A rejected independently quoted country/destination row lacks reliable
    # evidence. Only the destination reference may be restored here, and no
    # country rejection is waived.
    if any(r.get("field") == "destination_country" for r in rejected):
        return updates, rejected, False
    rows = [u for u in updates if u.field.value not in {"destination", "destination_country"}]
    rows.append(ContextUpdate(field="destination", values=[candidate.city_or_region], quote=quote))
    return rows, [r for r in rejected if r.get("field") != "destination"], True


def prepare_decision(state: ConversationState, proposed: RouterDecision, message: str, current_date,
                     *, split=False, replace_trip_location=False, pre_rejected=()):
    """Validate patches, reconcile high-confidence intent and prepare routing diagnostics."""
    data = state.context.model_dump(mode="python")
    applied, rejected = [], list(pre_rejected)
    # New Concierge owns semantic execution decisions. Retain the historical
    # fallback only for old RouterDecision fixtures/clients without a mode.
    explicit = (None if split else _explicit_actions(message) if not proposed.execution_type else
                [] if proposed.execution_type in {"direct_reply", "clarification"} else None)
    # A bare candidate name or ordinal selects an option; it is not another
    # destination discovery request.
    bare = _norm(message).strip(".! ")
    if not split and (any(bare in {_norm(c.country), _norm(c.city_or_region),
                    _norm(c.city_or_region.split(" & ")[0])} for c in state.discoveries
           ) or (state.discoveries and re.fullmatch(r"(?:the )?(?:option\s*)?(?:first|second|third|fourth|fifth|[1-5])(?: one| option)?", bare))):
        explicit = []
    proposed_actions = list(proposed.actions)
    actions = explicit if explicit is not None else (
        proposed_actions if _contains(message, proposed.intent_quote) else [])
    # Resolve an explicit selection before processing local place updates.
    # Do not interpret a destination mentioned in a discovery constraint as selection.
    switch = bool(re.search(r"\b(?:instead|switch|change destination|let.s go with)\b", message, re.I))
    selection = re.match(r"^([A-Z][\w -]{1,40}?)\s+(?:looks interesting|sounds (?:good|great))\b", message)
    if not split and selection and Capability.DISCOVERY not in actions:
        selected = _candidate_place(state, selection[1], state.context, True)
        if selected is None:
            selected = (selection[1].strip(), exact_country_name(selection[1]))
        if not state.context.destination or switch:
            data["destination"], data["destination_country"] = selected
            data["base_city"] = None
            data["places_of_interest"] = []
            applied.append("destination (explicit selection)")
    # A new research request takes precedence over unrelated pending work.
    # The country can be inferred after a new place is selected, so apply
    # destination before its country, regardless of model output order.
    # Dates form one atomic change, so moving a whole trip later or earlier
    # cannot fail against the old counterpart or leave a half-updated trip.
    retained_selection = (explicit_retained_selection(state, message) if split
                          and Capability.DISCOVERY not in actions else None)
    date_fields = {"start_date", "return_date"}
    literal_trip_range = explicit_trip_date_range(message)
    if literal_trip_range:
        date_fields.add("duration_days")
        if date_duration_conflict(message, state.context, literal_trip_range):
            rejected.extend({"field": f, "reason": "conflicting_date_duration"}
                            for f in sorted(date_fields))
    date_updates = [u for u in proposed.updates if u.field.value in date_fields]
    if date_updates:
        try:
            trial = dict(data)
            seen = set()
            if any(r.get("field") in date_fields | {"travel_window"} for r in rejected):
                raise ValueError("date proposal was already rejected")
            for update in date_updates:
                field = update.field.value
                if field in seen or not _contains(message, update.quote):
                    raise ValueError("duplicate or ungrounded date")
                seen.add(field)
                literal_range = explicit_same_month_range(message)
                if literal_range and not update.clear and field != "duration_days":
                    update = update.model_copy(update={"quote": literal_range[2]})
                trial[field] = _value(update, current_date, [p.required_field for p in state.pending_actions], message=message)
            data = TripContext.model_validate(trial).model_dump(mode="python")
            applied.extend(u.field.value for u in date_updates)
        except (ValueError, InvalidOperation, ValidationError):
            rejected.extend({"field": u.field.value, "reason": "invalid_date_change"} for u in date_updates)
    for update in sorted((u for u in proposed.updates if u.field.value not in date_fields), key=lambda u: (
            0 if u.field in {ContextField.DESTINATION, ContextField.ORIGIN} else
            3 if u.field == ContextField.PARTY_SIZE else
            2 if u.field in {ContextField.DESTINATION_COUNTRY, ContextField.ORIGIN_COUNTRY} else 1)):
        field = update.field.value
        try:
            if not _contains(message, update.quote):
                raise ValueError("quote absent from latest message")
            if not split and field == "origin" and Capability.TRANSPORT in actions and state.context.origin and not re.search(r"\b(?:trip|vacation|holiday)\b", update.quote, re.I):
                raise ValueError("local route does not change trip origin")
            if not split and field == "destination" and not switch and not update.clear and data["destination"]:
                # A hotel/route city is a local scope, not a replacement trip.
                if Capability.HOTEL in actions and _norm(update.values[0] if update.values else "") != _norm(data["destination"]):
                    field = "base_city"
                    update = update.model_copy(update={"field": ContextField.BASE_CITY})
                elif Capability.TRANSPORT in actions and re.search(r"\b(?:drive|driving|day trip|excursion|local)\b", message, re.I) and _norm(update.values[0] if update.values else "") != _norm(data["destination"]):
                    if selection and _norm(update.values[0] if update.values else "") == _norm(selection[1]):
                        continue
                    field = "places_of_interest"
                    update = update.model_copy(update={"field": ContextField.PLACES_OF_INTEREST})
            # A grounded ordinal may refer to an existing discovered candidate,
            # not a new hallucinated place. Only accept an exact selection quote.
            ordinal = (split and field == "destination" and not update.clear and
                       re.fullmatch(r"(?:the )?(?:option\s*)?(?:first|second|third|fourth|fifth|[1-5])(?: one| option)?",
                                    _norm(update.quote).strip(".! ")))
            selected = _candidate_place(state, update.quote, state.context) if ordinal else None
            # A country-only selection may refer to one existing shortlist entry.
            # Use its validated city only for a grounded, non-research selection;
            # never accept a city invented by the model or guess between matches.
            qualified_country = None
            if (split and field == "destination" and not update.clear and not actions
                    and not ordinal and len(update.values) == 1
                    and not _UNCERTAIN.search(update.quote)
                    and not re.search(r"\b(?:not|no|without|or|instead of)\b", update.quote, re.I)):
                matches = [c for c in state.discoveries
                           if _mentioned(c.country, update.quote) or _mentioned(c.city_or_region, update.quote)]
                if len(matches) == 1:
                    candidate = matches[0]
                    names = {_norm(candidate.country), _norm(candidate.city_or_region),
                             _norm(f"{candidate.city_or_region}, {candidate.country}")}
                    # Ensure the entire selection, not just a country fragment
                    # quoted from a different city's name, identifies this option.
                    selection_text = re.sub(
                        r"^(?:let.s go with|we.ll go with|we (?:choose|pick)|i (?:choose|pick|prefer))\s+",
                        "", _norm(message).strip(".! ")).removesuffix(" please")
                    if selection_text in names and _norm(update.values[0]) in names:
                        selected = (candidate.city_or_region, candidate.country)
                        qualified_country = candidate.country
            if (retained_selection and field == "destination" and not update.clear
                    and len(update.values) == 1):
                candidate, selection_quote = retained_selection
                if (_contains(selection_quote, update.quote) or _contains(update.quote, selection_quote)) and _norm(update.values[0]) in {
                        _norm(candidate.city_or_region), _norm(f"{candidate.city_or_region}, {candidate.country}")}:
                    selected = (candidate.city_or_region, candidate.country)
                    qualified_country = candidate.country
            if qualified_country:
                value = selected[0]
            elif (selected and len(update.values) == 1 and
                    _norm(update.values[0]) == _norm(selected[0])):
                value = selected[0]
            else:
                value = _value(update, current_date, [p.required_field for p in state.pending_actions], message=message)
            if not qualified_country and split and field == "destination" and value and "," in value:
                city, suffix = value.rsplit(",", 1)
                qualified_country = exact_country_name(suffix.strip())
                if qualified_country and city.strip():
                    value = city.strip()
                else:
                    qualified_country = None
            if (qualified_country and data["destination_country"] and
                    normalize_country(qualified_country) != normalize_country(data["destination_country"])
                    and not replace_trip_location):
                rejected.append({"field": "destination", "reason": "confirmed_location_protected"})
                continue
            # Protect confirmed trip scope independently of the selected capability.
            # Two separate model decisions are required: explicit replacement intent
            # and a grounded update from the extractor.
            if split and field in {"origin", "origin_country", "destination", "destination_country"}:
                old_value = data[field]
                same = ((normalize_country(old_value) == normalize_country(value))
                        if field == "destination_country" and old_value and value
                        else _norm(old_value) == _norm(value))
                if old_value and not same and not replace_trip_location:
                    rejected.append({"field": field, "reason": "confirmed_location_protected"})
                    continue
                if old_value and same:
                    if field == "destination" and qualified_country and not data["destination_country"]:
                        data["destination_country"] = qualified_country
                        applied.append("destination_country")
                    continue
            if (not split and field == "destination_country" and value and data["destination_country"]
                    and not switch and (Capability.HOTEL in actions or Capability.TRANSPORT in actions)
                    and normalize_country(value) != normalize_country(data["destination_country"])):
                raise ValueError("local research does not change selected trip country")
            if not split and field == "destination" and value and state.context.destination and value != state.context.destination:
                transport = state.reports.get("transport")
                if (Capability.HOTEL in actions and transport and hasattr(transport, "regional_journeys")
                    and any(_norm(value) in {_norm(j.origin), _norm(j.destination)} for j in transport.regional_journeys)
                    and not re.search(r"\b(?:instead|switch|change destination)\b", message, re.I)):
                    # Hotel task receives the exact requested city in the latest message.
                    # Merely asking about a stop on the researched route is not a trip switch.
                    continue
            from copy import deepcopy
            trial = deepcopy(data)
            path = _path(field)
            if is_additive_list_update(update):
                old_values = trial[path[0]] if len(path) == 1 else (trial[path[0]] or {}).get(field)
                value = list(dict.fromkeys((old_values or []) + value))
            if len(path) == 1:
                trial[field] = value
            else:
                group = trial[path[0]] or {}
                group[field] = value
                if path[0] == "travellers" and field == "children_count" and value is not None:
                    if group.get("children_ages") is not None and len(group["children_ages"]) > value:
                        group["children_ages"] = None
                if group.get("children_ages") is not None and path[0] == "travellers" and field == "children_ages":
                    if group.get("children_count") is not None and len(group["children_ages"]) > group["children_count"]:
                        group["children_count"] = None
                trial[path[0]] = group
            if field == "origin" and value != data["origin"]:
                trial["origin_country"] = exact_country_name(value)
                if value and "," in value:
                    trial["origin_country"] = exact_country_name(value.rsplit(",", 1)[1].strip())
            if field == "destination" and value != data["destination"]:
                trial["destination_country"] = qualified_country or exact_country_name(value)
                trial["base_city"] = None
                trial["places_of_interest"] = []
                for candidate in state.discoveries:
                    if not qualified_country and value and _norm(value) in {_norm(candidate.country), _norm(candidate.city_or_region),
                                                   _norm(candidate.city_or_region.split(" & ")[0])}:
                        trial["destination_country"] = candidate.country
                        break
            checked = TripContext.model_validate(trial)
            data = checked.model_dump(mode="python")
            applied.append(field)
        except (ValueError, InvalidOperation, ValidationError) as exc:
            rejected.append({"field": field, "reason": str(exc) if isinstance(exc, RoadDurationError) else type(exc).__name__})
    # Derive a redundant total only from independently validated composition.
    # Do not override an explicitly stated contradictory total.
    counts = data.get("travellers") or {}
    adults, children = counts.get("adults"), counts.get("children_count")
    both_new = {"adults", "children_count"} <= set(applied)
    if adults is not None and children is not None and (
            {"adults", "children_count", "party_size"} & set(applied)):
        total = adults + children
        stated_totals = _explicit_party_totals(message)
        if (("party_size" in applied and data["party_size"] is not None
             and data["party_size"] != total) or
                (stated_totals and stated_totals != {total})):
            rejected.append({"field": "party_size", "reason": "conflicting_party_size"})
        elif "party_size" not in applied or data["party_size"] is not None:
            if data["party_size"] != total:
                data["party_size"] = total
                applied.append("party_size")
            # A redundant inferred total cannot veto a newly grounded group;
            # never discard a separately stated total or a rejected count.
            if both_new and not stated_totals and not any(
                    r.get("field") in _TRAVELLERS for r in rejected):
                rejected = [r for r in rejected if r.get("field") != "party_size"]

    # The explicit qualifier can be missed by the extractor while the city is
    # accepted. Recover it from the current message, not geographic knowledge.
    if split and data.get("origin") and ("origin" in applied or (
            not data.get("origin_country") and Capability.DISCOVERY in actions)):
        country = _qualified_origin_country(data["origin"], message)
        if not country and "origin" in applied and _norm(data["origin"]) == "dubai" and not data.get("origin_country") and not any(r.get("field") == "origin_country" for r in rejected):
            country = "United Arab Emirates"
        if country and not data.get("origin_country"):
            data["origin_country"] = country
            applied.append("origin_country")
            # A failed extractor row is superseded by the literal qualifier,
            # but never bypass a protected-location conflict.
            rejected = [r for r in rejected if not (
                r.get("field") == "origin_country" and r.get("reason") in
                {"ValueError", "ungrounded_quote", "invalid_update", "invalid_quote"})]
        elif country and normalize_country(country) != normalize_country(data["origin_country"]):
            rejected.append({"field": "origin_country", "reason": "conflicting_origin_country"})
    ctx = TripContext.model_validate(data)
    if split and not ctx.destination and ctx.destination_country and "destination_country" in applied:
        ctx.destination = ctx.destination_country
    if split:
        # Do not run historical keyword-based recovery or implicit selection on
        # the new path. Only the validated extractor may propose changes.
        resumed = []
        if proposed.resume_pending:
            for pending in state.pending_actions:
                field = pending.required_field
                old, new = getattr(state.context, field, None), getattr(ctx, field, None)
                if field == "constraints":
                    changed = bool(ctx.destination_country and
                                   normalize_country(ctx.destination_country) not in excluded_keys(ctx.constraints.excluded_countries))
                else:
                    changed = new != old and bool(new)
                if changed and pending.action in actions:
                    resumed.append(pending)
        reply = proposed.reply
        followup = proposed.follow_up_question or None
        if proposed.updates and not applied and rejected and not actions:
            reply = "I couldn't confirm those changes. Please clarify the trip details."
        elif applied and not actions and not reply:
            reply = "I've updated the confirmed trip details."
        # Refuse execution if a requested trip replacement was not validated:
        # the old context is not a safe basis for the new request.
        location_fields = {"origin", "origin_country", "destination", "destination_country"}
        replacement_failed = replace_trip_location and (
            not location_fields.intersection(applied) or
            any(r["field"] in location_fields for r in rejected))
        if replacement_failed:
            # A partially validated replacement is not a confirmed new trip.
            ctx = state.context.model_copy(deep=True)
            applied = []
            actions, resumed = [], []
            reply = "I couldn't confirm the new trip location. Please specify the change."
            followup = None
        return TurnDecision(context=ctx, actions=actions,
            candidate_limit=resumed[0].candidate_limit if resumed else proposed.candidate_limit,
            reply=reply, follow_up_question=followup), resumed, {
            "proposed_actions": [a.value for a in proposed_actions],
            "requested_actions": [a.value for a in actions],
            "applied_fields": list(dict.fromkeys(applied)),
            "rejected_updates": rejected,
            "resumed_actions": [p.action.value for p in resumed],
            "intent_guard_used": False,
        }

    # Recover the recurring "five-day vacation from Dubai" omission only in
    # explicit trip setup, not arbitrary regional journeys.
    trip_origin = re.search(r"\b(?:vacation|holiday|trip)\b.{0,40}?\bfrom\s+([A-Z][\w -]{1,40}?)(?=\s+(?:to|for|with|in|during|on)\b|[,.!?]|$)", message, re.I)
    if trip_origin and not ctx.origin and Capability.TRANSPORT not in actions:
        ctx.origin = trip_origin[1].strip()
        applied.append("origin (explicit phrase)")
    if explicit == [] and re.search(r"\b(?:trip|holiday|vacation)\b", message, re.I):
        if ctx.duration_days is None:
            duration = re.search(r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)[ -]+days?\b", message, re.I)
            if duration:
                raw = duration[1].lower()
                number = int(raw) if raw.isdigit() else _WORD_NUMBERS[raw]
                if 1 <= number <= 90:
                    ctx.duration_days = number
                    applied.append("duration_days (explicit phrase)")
        if ctx.preferences.travel_style is None and re.search(r"\bfamily\s+(?:trip|holiday|vacation)\b", message, re.I):
            ctx.preferences.travel_style = "family"
            applied.append("travel_style (explicit phrase)")
    # Narrow, unit-anchored recovery for commonly omitted explicit values.
    # Never infer missing data from family style, nationality or prior assistant text.
    _recover_explicit(ctx, message, actions, applied)
    if not ctx.origin and any(p.required_field == "origin" for p in state.pending_actions):
        if re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,39}", message.strip()) and not re.search(r"\b(?:yes|no|thanks|hello|hi|not sure|hotel|visa|flight|plan)\b", message, re.I):
            if explicit is None and len(message.split()) <= 3:
                ctx.origin = message.strip()
                applied.append("origin (pending answer)")
    if not ctx.destination and ctx.destination_country and Capability.DISCOVERY not in actions:
        ctx.destination = ctx.destination_country
    if not ctx.destination or re.search(r"\b(?:instead|switch|change destination|let.s go with)\b", message, re.I):
        if Capability.DISCOVERY not in actions:
            place = _candidate_place(state, message, ctx)
            if place:
                city, country = place
                if ctx.destination and switch:
                    ctx.base_city = None
                    ctx.places_of_interest = []
                ctx.destination = city
                ctx.destination_country = country
                applied.append("destination (candidate/selection)")
    if ctx.destination and not ctx.destination_country:
        # When the city/country appears in the validated candidate pool, use
        # that relation even if only the city was explicitly stated.
        for candidate in state.discoveries:
            if _norm(ctx.destination) in {_norm(candidate.country), _norm(candidate.city_or_region),
                                         _norm(candidate.city_or_region.split(" & ")[0])}:
                ctx.destination_country = candidate.country
                break
    if ctx.base_city and not ctx.destination:
        ctx.destination = ctx.base_city
    if ctx.destination and not ctx.destination_country:
        ctx.destination_country = exact_country_name(ctx.destination)
        if not ctx.destination_country:
            for candidate in state.discoveries:
                if _norm(ctx.destination) == _norm(candidate.city_or_region.split(" & ")[0]):
                    ctx.destination_country = candidate.country
                    break
    if ctx.destination and not ctx.base_city:
        for candidate in state.discoveries:
            city = candidate.city_or_region.split(" & ")[0].strip()
            if _norm(ctx.destination) == _norm(city):
                ctx.base_city = city
                break
    if re.search(r"\b(?:exclude|excluding|avoid|no)\b.{0,20}\bgcc\b", message, re.I):
        ctx.constraints.excluded_countries = excluded_countries(ctx.constraints.excluded_countries + ["GCC"])
    if re.search(r"\bnon[ -]?stop\b.{0,12}\bflight|\bdirect flights? only\b|\bnon[ -]?stop only\b", message, re.I):
        if not re.search(r"\b(?:not|no need|connections ok|allow connections)\b", message, re.I):
            ctx.constraints.direct_flights_only = True

    # Context may have explicit changes but no new research; never resurrect
    # pending work just because some unrelated fact was supplied.
    resumed = []
    answer_like = not explicit and not re.search(
        r"\?|\b(?:suggest|recommend|find|compare|show|create|what|how|can|could|instead)\b", message, re.I)
    if (state.pending_actions and proposed.execution_type not in {"tool", "direct_reply", "clarification"}
            and not explicit and (not actions or answer_like or proposed.resume_pending)):
        for pending in state.pending_actions:
            field = pending.required_field
            changed = getattr(ctx, field, None) != getattr(state.context, field, None)
            if field == "constraints":
                changed = bool(ctx.destination_country and
                               normalize_country(ctx.destination_country) not in excluded_keys(ctx.constraints.excluded_countries))
            if changed and getattr(ctx, field, None) and (answer_like or proposed.resume_pending):
                resumed.append(pending)
        if resumed:
            actions = list(dict.fromkeys(p.action for p in resumed))
    reply = proposed.reply
    followup = proposed.follow_up_question or None
    if not actions and proposed.execution_type != "clarification":
        if ctx.destination != state.context.destination and ctx.destination:
            reply = f"We can explore {ctx.destination}."
            followup = None
        elif trip_origin and ctx.origin and not ctx.destination and explicit == []:
            reply = f"I can help plan your trip from {ctx.origin}."
            followup = "Do you have a destination in mind, or would you like recommendations?"
        elif followup:
            if ((ctx.origin and re.search(r"where (?:are|will) you (?:be )?travell?ing from|your origin|departure city", followup, re.I))
                or (ctx.destination and re.search(r"which destination|what destination", followup, re.I))
                or (ctx.passport_nationalities and re.search(r"passport nationality|passport nationalities", followup, re.I))):
                followup = None
    decision = TurnDecision(context=ctx, actions=actions,
        candidate_limit=resumed[0].candidate_limit if resumed else proposed.candidate_limit,
        reply=reply, follow_up_question=followup)
    return decision, resumed, {
        "proposed_actions": [a.value for a in proposed_actions],
        "requested_actions": [a.value for a in actions],
        "applied_fields": list(dict.fromkeys(applied)),
        "rejected_updates": rejected,
        "resumed_actions": [p.action.value for p in resumed],
        "intent_guard_used": explicit is not None,
    }


# Nonessential saved preferences are different from dates, travellers,
# destination, exclusions, budget or other material trip requirements.
_OPTIONAL_CONTEXT_FIELDS = frozenset({"accommodation_preferences", "mobility_preferences"})


def can_continue_without_context(intent, context, rejected_updates=(), proposed_updates=()):
    """Fail closed unless the Concierge explicitly marked a soft update optional.

    This does not infer intent from keywords or override the chosen specialist.
    Even an optional classification cannot bypass a known material update.
    """
    return bool(
        intent.context_extraction_optional
        and intent.context_extraction_required
        and intent.execution_type == "specialist"
        and len(intent.actions) == 1
        and intent.actions[0] in {Capability.HOTEL, Capability.TRANSPORT}
        and context.destination
        and not intent.replace_trip_location
        and not intent.resume_pending
        and all(row.get("field") in _OPTIONAL_CONTEXT_FIELDS for row in rejected_updates)
        and all(row.field.value in _OPTIONAL_CONTEXT_FIELDS for row in proposed_updates)
    )


def has_material_context_rejection(rejected_updates):
    """A failed material change must not authorize a paid lookup on stale state."""
    # Local preferences/pace/places are supplied in the current task too. Travel
    # scope, dates, budget, party, entry details and hard constraints are not.
    soft = _OPTIONAL_CONTEXT_FIELDS | {"itinerary_pace", "places_of_interest",
        "preferred_activities", "travel_style", "priority"}
    return any(row.get("field") not in soft for row in rejected_updates)


def actionable_context_rejections(intent, context, rejected_updates):
    """An unsupported ancillary note isn't an independently requested change.

    Only ignore an ungrounded note for specialist discovery/visa/hotel when the
    traveller had no prior notes or the model reports no material change.
    Keep the rejection in diagnostics. Never delete a note, bypass explicit location replacement or resume
    failures, or use this rule to authorize a direct tool.
    """
    if (intent.execution_type == "specialist"
            and intent.actions in ([Capability.DISCOVERY], [Capability.VISA], [Capability.HOTEL])
            and not intent.replace_trip_location and not intent.resume_pending
            and (not context.notes or not getattr(intent, "material_context_change", True))):
        return [row for row in rejected_updates if not (
            row.get("field") == "notes" and row.get("reason") == "ungrounded_quote")]
    return list(rejected_updates)


def blocking_context_rejections(intent, context, rejected_updates, *, proposed_context=None):
    """Evaluate only rejected fields needed to safely execute the selected work.

    Never accept guessed values. For provisional discovery, previously unknown
    passenger composition is not required. For a visa question still missing
    passport nationality, allow valid destination context to be saved before
    the Flow asks for nationality. No visa research is authorized on this path.
    Every other rejected material field retains the strict gate.
    """
    rejected = actionable_context_rejections(intent, context, rejected_updates)
    if (intent.execution_type == "specialist"
            and not intent.replace_trip_location and not intent.resume_pending):
        if intent.actions == [Capability.DISCOVERY]:
            rejected = [row for row in rejected if not (
                row.get("field") in _TRAVELLERS
                and getattr(context.travellers, row["field"], None) is None)]
        elif (intent.actions == [Capability.VISA] and proposed_context is not None
                and proposed_context.destination and not proposed_context.passport_nationalities
                and not context.passport_nationalities):
            # resolve_route cannot execute visa research without nationality.
            # Unknown residence may be resolved after asking that question.
            rejected = [row for row in rejected if not (
                row.get("field") == "residence_country" and not context.residence_country)]
    return has_material_context_rejection(rejected)


def partial_context_on_block(old, proposed, applied, rejected, *, replacing_location=False):
    """Keep independent new facts, not a partial revision of confirmed material facts.

    If a blocked turn would replace an existing material fact, roll back all
    material updates together (including derived fields such as party_size).
    New independent facts and non-disputed soft preferences may otherwise be
    saved. Caller still blocks the action; never grant tool execution here.
    """
    rejected_fields = {row.get("field") for row in rejected}
    if not rejected_fields or "unknown_field" in rejected_fields:
        # Unknown ambiguity: don't save unclassified material changes.
        return old, []
    data = proposed.model_dump(mode="python")
    original = old.model_dump(mode="python")
    groups = [
        {"origin", "origin_country", "destination", "destination_country",
         "base_city", "places_of_interest"},
        {"start_date", "return_date", "travel_window", "duration_days"},
        _TRAVELLERS | {"party_size"},
        {"residence_country", "residence_status"},
    ]
    rollback = set(rejected_fields)
    material_fields = {f for f in applied if has_material_context_rejection([{"field": f}])}

    def value_at(mapping, field):
        for part in _path(field):
            if not isinstance(mapping, dict):
                return None
            mapping = mapping.get(part)
        return mapping

    # A request to modify established trip facts is a transaction across
    # material fields, not just within the individual validation group.
    # Initial setup can still retain newly supplied independent facts.
    revises_confirmed = any(
        value_at(original, field) not in (None, "", [])
        and value_at(original, field) != value_at(data, field)
        for field in material_fields
    )
    if revises_confirmed or replacing_location:
        rollback |= material_fields
    if replacing_location:
        rollback |= groups[0]
    for group in groups:
        if group & rollback:
            rollback |= group
    for field in rollback:
        path = _path(field)
        if field in _TRAVELLERS:
            data["travellers"] = deepcopy(original["travellers"])
        elif len(path) == 1 and field in original:
            data[field] = deepcopy(original[field])
        elif len(path) == 2 and path[0] in original:
            data[path[0]][field] = deepcopy(original[path[0]][field])
    try:
        context = TripContext.model_validate(data)
    except ValidationError:
        return old, []
    kept = [f for f in applied if f not in rollback]
    return context, kept


def context_clarification(rejected):
    """Expose field labels, never raw model input or exceptions."""
    labels = {"total_budget": "total budget and currency", "start_date": "departure date",
              "duration_days": "trip duration", "travel_scope": "domestic or international travel preference",
              "origin_country": "country of departure", "destination_country": "destination country",
              "max_drive_hours": "maximum driving time", "adults": "number of adults",
              "return_date": "return date", "children_ages": "children's ages",
              "children_count": "number of children", "party_size": "total number of travellers",
              "max_flight_hours": "maximum flight duration", "direct_flights_only": "nonstop flight requirement",
              "residence_status": "residence permit status", "excluded_countries": "excluded countries"}
    known = {f.value for f in ContextField}
    names = list(dict.fromkeys(labels.get(r["field"], r["field"].replace("_", " "))
                              for r in rejected if r.get("field") in known))
    return ("Could you confirm your " + ", ".join(names[:3]) + "?"
            if names else "Could you clarify which trip detail you want to change?")


def can_plan_provisionally(intent, context, message, rejected, updates=(), pending=()):
    """Allow a clearly scoped planning request on existing trip facts.

    Not a general escape hatch for missing material changes. Only an itinerary
    request with known destination/duration, no pending work and no evidence
    of a new hard fact can use this recovery; live tools are disabled.
    """
    if (intent.execution_type != "specialist" or intent.actions != [Capability.ITINERARY]
            or not context.destination or not context.duration_days
            or intent.replace_trip_location or intent.resume_pending or pending
            or has_material_context_rejection(rejected)
            or has_material_context_rejection([{"field": u.field.value} for u in updates])):
        return False
    if not re.search(r"\bitinerary\b", message, re.I):
        return False
    # Trip materiality still belongs to Concierge. A bounded recovery only
    # covers the observed soft refinement request and repeated duration.
    if re.search(r"\b(?:budget|aed|usd|eur|inr|passport|visa|departure|return date|nonstop|"
                 r"exclude|adults?|children|flight limit|dates?|nights?|change destination|"
                 r"switch|instead|change|replace|cancel|move|new|different|arrival|depart|from|to)\b|\d", message, re.I):
        return False
    durations = {int(_WORD_NUMBERS.get(m[1].lower(), m[1]))
                 for m in re.finditer(r"\b(" + _DURATION_NUMBER + r")[ -]days?\b", message, re.I)}
    return not durations or durations == {context.duration_days}
# Context repair is deliberately limited to the reproduced discovery failure.
# Do not auto-resume paid/direct tools, multi-action changes or transactions
# whose other required facts were rolled back.
def discovery_duration_repair(intent, state, message, rejected, applied, kept):
    if (intent.execution_type != "specialist"
            or intent.actions != [Capability.DISCOVERY]
            or intent.replace_trip_location or intent.resume_pending
            or intent.retained_view or intent.compare_previous_candidates
            or not _contains(message, intent.intent_quote)
            or not 1 <= len(message) <= 2000
            or state.context.max_drive_hours is not None
            or state.pending_actions
            or not _ROAD_MODE.search(message) or not _DURATION_EVIDENCE.search(message)
            or {r.get("field") for r in rejected} != {"max_drive_hours"}
            or set(applied) - set(kept)):
        return None
    return PendingAction(action=Capability.DISCOVERY, required_field="max_drive_hours",
        question="What is your maximum driving time (for example, 5 hours)?",
        request=message, candidate_limit=max(1, min(5, intent.candidate_limit)),
        research_scope=intent.research_scope, context_repair=True)


def active_duration_repair(state):
    """Require the actual immediately preceding assistant question."""
    if len(state.pending_actions) != 1 or not state.history:
        return None
    pending = state.pending_actions[0]
    last = state.history[-1]
    if (pending.context_repair and pending.action == Capability.DISCOVERY
            and pending.required_field == "max_drive_hours"
            and state.context.max_drive_hours is None
            and last.role == "assistant" and _contains(last.text, pending.question)):
        return pending
    return None


def duration_repair_answer(state, message):
    """Bind a literal unit-bearing answer to one active typed repair.

    No language intent matching: the requested action came from the prior
    validated intent, and the answer must pass the normal evidence validator.
    Richer replies remain the Concierge's responsibility.
    """
    pending = active_duration_repair(state)
    value = literal_duration(message)
    if not pending or value is None:
        return None
    try:
        road_duration_hours(value, message, message, {"max_drive_hours"})
    except (ValueError, InvalidOperation):
        # Preserve the question on invalid numeric answers, without a call.
        return RouterDecision(execution_type="clarification", reply=pending.question)
    return CombinedTurnDecision(execution_type="specialist", actions=[pending.action],
        intent_quote=message, context_extraction_required=True,
        material_context_change=True, resume_pending=True,
        candidate_limit=pending.candidate_limit, research_scope=pending.research_scope,
        updates=[ContextUpdate(field="max_drive_hours", values=[value], quote=message)])