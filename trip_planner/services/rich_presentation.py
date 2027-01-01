"""Response-only, tool-free visual affordances for grounded presentation.

These URLs are never fetched by the server nor loaded automatically by the UI.
A map search is not a verified place ID, route, price, or booking link.
"""
import ipaddress
import re
from decimal import Decimal, InvalidOperation
from urllib.parse import parse_qsl, urlencode, urlsplit

from pydantic import ValidationError

from trip_planner.models.presentation import (
    AdvisorPresentation, CostBar, CostChart, PlaceActions, PresentationLink,
)

_MAPS = "https://www.google.com/maps/"
_AMOUNT = r"(?:0|[1-9]\d{0,2}(?:,\d{3})*|[1-9]\d*)(?:\.\d+)?"
_COST = re.compile(
    rf"^([A-Z]{{3}}) ({_AMOUNT})(?:–([A-Z]{{3}}) ({_AMOUNT}))? "
    r"\(illustrative whole-party estimate\)\."
)
_CATEGORIES = {"Transport", "Accommodation", "Meals", "Activities", "Other costs", "Contingency"}
_SENSITIVE_QUERY = re.compile(r"(?:token|password|secret|credential|api.?key|signature|session|auth)", re.I)


def _safe_query_text(text):
    return (isinstance(text, str) and 0 < len(text) <= 240
            and not re.search(r"[\x00-\x1f\x7f<>|{}\[\]@]|https?://|www\.", text, re.I))


def _map_links(label, location):
    if not _safe_query_text(label) or (location and not _safe_query_text(location)):
        return []
    query = label if not location else f"{label}, {location}"
    if len(query) > 300:
        return []
    return [
        PresentationLink(kind="map_search", url=_MAPS + "search/?" + urlencode({"api": 1, "query": query})),
        # Origin is deliberately omitted: let the traveller choose it in Maps.
        PresentationLink(kind="directions", url=_MAPS + "dir/?" + urlencode({"api": 1, "destination": query})),
    ]


def safe_related_url(value):
    """A conservative link policy, not a verification of the page's content."""
    if not isinstance(value, str) or len(value) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        return False
    try:
        url = urlsplit(value)
        host = url.hostname
        if (url.scheme != "https" or not host or "." not in host or url.username or url.password
                or url.port not in (None, 443) or host.endswith((".local", ".internal", ".localhost"))
                or url.fragment and _SENSITIVE_QUERY.search(url.fragment)
                or any(_SENSITIVE_QUERY.search(key) for key, _ in parse_qsl(url.query))):
            return False
        try:
            ipaddress.ip_address(host)
            return False  # no literal IP link, even if publicly routable
        except ValueError:
            return True
    except (ValueError, UnicodeError):
        return False


def _place_action(footnotes, record, label, table_index=None, row_index=None):
    location, ids, _ = record
    links = _map_links(label, location)
    if not links:
        return None
    # Only show one cited related research page; do not call it an official
    # website or reservation link. Sources stay in the existing footer too.
    page = next((u for u in footnotes.related_place_sources(ids) if safe_related_url(u)), None)
    if page:
        links.append(PresentationLink(kind="related_page", url=page))
    return PlaceActions(label=label, table_index=table_index, row_index=row_index, links=links)


def cost_chart(table, table_index):
    """Scale the existing canonical estimates, never calculate a new total.
    Any unsupported form, mixed currency, or partial row fails closed.
    """
    if table.kind != "costs" or len(table.rows) > 6:
        return None
    bars, currencies, categories = [], set(), set()
    try:
        for i, (category, detail) in enumerate(table.rows):
            if category not in _CATEGORIES or category in categories:
                return None
            categories.add(category)
            match = _COST.match(detail)
            if not match:
                return None
            currency, minimum, upper_currency, maximum = match.groups()
            if upper_currency and upper_currency != currency:
                return None
            currencies.add(currency)
            low = Decimal(minimum.replace(",", ""))
            high = Decimal((maximum or minimum).replace(",", ""))
            bars.append(CostBar(row_index=i, minimum=low, maximum=high))
        if len(currencies) != 1 or not any(b.maximum > 0 for b in bars):
            return None
        return CostChart(table_index=table_index, currency=currencies.pop(), bars=bars)
    except (ValueError, InvalidOperation, ValidationError):
        return None


def enrich_presentation(presentation, answer, footnotes):
    """Add display metadata only for intact tables and one explicit place.
    No new history/session fields, schema changes for specialists, or LLM input.
    """
    tables = presentation.tables if presentation else []
    records = footnotes.place_records()
    actions, charts = [], []
    used = set()
    try:
        for i, table in enumerate(tables):
            if answer.count(table.markdown()) != 1:
                # Leave the existing prose/table unchanged if the visual
                # contract no longer matches the reply exactly.
                return presentation
            if table.kind == "costs":
                chart = cost_chart(table, i)
                if chart:
                    charts.append(chart)
            kind = "hotels" if table.kind == "hotel_comparison" else table.kind
            for j, row in enumerate(table.rows):
                key = (kind, row[0])
                if key not in records:
                    continue
                item = _place_action(footnotes, records[key], row[0], i, j)
                if item and len(actions) < 30:
                    actions.append(item)
                    used.add(key)
        # Single-option answers should not redisplay the entire shortlist.
        standalone = [(key, record) for key, record in records.items()
                      if record[2] and key not in used
                      and re.search(r"(?<![\w])" + re.escape(key[1]) + r"(?![\w])", answer)]
        if not tables and len(standalone) == 1:
            key, record = standalone[0]
            item = _place_action(footnotes, record, key[1])
            if item:
                actions.append(item)
        if not tables and not actions:
            return presentation
        return AdvisorPresentation(tables=tables, place_actions=actions, cost_charts=charts)
    except (ValidationError, ValueError, UnicodeError):
        return presentation