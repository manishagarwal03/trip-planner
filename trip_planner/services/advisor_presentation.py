"""Lossless layout projection, not a new research or generation stage.

Only recognize canonical compact renderer sections; do not guess from arbitrary
model prose. Unsupported/oversized sections remain readable in their old format.
"""
import re
from pydantic import ValidationError
from trip_planner.models.presentation import AdvisorPresentation, PresentationTable

_COSTS = {"Transport", "Accommodation", "Meals", "Activities", "Other costs", "Contingency"}
_HEAD = re.compile(r"^\*\*(.+?)\*\*(?: — ([^\n]+))?\n([\s\S]+)$")
_COST = re.compile(r"^\*\*(.+?)\*\* — ([\s\S]+)$")
_UNSAFE = re.compile(r"https?://|www\.|\]\s*\(|<\s*/?\s*[a-zA-Z]|\[\[TABLE_", re.I)
_COLUMNS = {"destinations": ["Destination", "Why consider it"],
            "hotels": ["Stay", "Location", "Details"],
            "hotel_comparison": ["Stay", "Comparison"],
            "itinerary": ["Day", "Plan"],
            "costs": ["Category", "Indicative estimate & assumptions"]}


def _flatten(text):
    # Join lines without collapsing factual text or changing bullet semantics.
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def _row(block, section, labels):
    match = _HEAD.fullmatch(block)
    if match:
        name, location, detail = match.groups()
        numbered = re.fullmatch(r"\d+\. (.+)", name)
        if numbered and numbered[1] in labels and not location:
            return "destinations", [numbered[1], _flatten(detail)]
        if section in {"hotel", "hotel_compare"} and location and name in labels:
            return "hotels", [name, location, _flatten(detail)]
        day = re.match(r"^(Day \d+:) .+", name)
        if section == "itinerary" and day and day[1] in labels and not location:
            return "itinerary", [name, _flatten(detail)]
    match = _COST.fullmatch(block)
    if section == "hotel_compare" and match and match[1] in labels:
        return "hotel_comparison", [match[1], _flatten(match[2])]
    if (section == "itinerary" and match and match[1] in _COSTS
            and "(illustrative whole-party estimate)." in match[2]):
        return "costs", [match[1], _flatten(match[2])]
    return None


def project_tables(draft, labels=()):
    """Return (display draft, metadata) without changing any fact or ordering."""
    from trip_planner.services.response_synthesis import strip_citations
    if _UNSAFE.search(draft):
        return draft, None
    clean = strip_citations(draft)
    blocks = clean.split("\n\n")
    section = ""
    output, tables = [], []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if block in {"**Where to stay**", "**Comparing your shortlisted stays**"}:
            section = "hotel" if block == "**Where to stay**" else "hotel_compare"
        elif block in {"**Suggested itinerary**", "**Estimated trip cost**"}:
            section = "itinerary"
        elif block in {"**Flights**", "**Getting around**", "**Visa and entry**", "**Things to do**"}:
            section = ""
        item = _row(block, section, labels)
        if not item:
            output.append(block)
            i += 1
            continue
        kind, row = item
        j, rows = i + 1, [row]
        while j < len(blocks):
            candidate = _row(blocks[j], section, labels)
            if not candidate or candidate[0] != kind:
                break
            rows.append(candidate[1])
            j += 1
        if len(rows) >= 2 and len(tables) < 4 and len({r[0] for r in rows}) == len(rows):
            try:
                table = PresentationTable(kind=kind, columns=_COLUMNS[kind], rows=rows)
            except ValidationError:
                table = None
            if table:
                tables.append(table)
                output.append(table.markdown())
                i = j
                continue
        output.extend(blocks[i:j])
        i = j
    if not tables:
        return draft, None
    # Keep locally calculated totals intact; lead with the total for budget-only
    # answers, leave itinerary+budget totals in their original order.
    if all(t.kind == "costs" for t in tables):
        total = next((b for b in output if b.startswith(("**Estimated total** —", "**Partial estimated subtotal** —"))), None)
        if total:
            output.remove(total)
            heading = output.index("**Estimated trip cost**") if "**Estimated trip cost**" in output else -1
            output.insert(heading + 1, total)
    # Move an existing, concise booking/verification takeaway to the end of
    # fallback answers rather than inventing a recommendation or repeating it.
    takeaway_candidates = (
        "Confirm amenities and room availability for your dates before booking.",
        "These are provisional options; exact availability and total trip cost are not confirmed.",
        "Provisional plan; confirm opening hours and travel conditions. Keep arrival and departure activities flexible until travel timings are confirmed.",
    )
    for sentence in takeaway_candidates:
        # Keep the original wording verbatim for the existing anchor guard.
        if sentence in output:
            output.remove(sentence)
            output.append("**Bottom line:** " + sentence)
            break
    else:
        overall = next((b for b in output if b.startswith("**Overall value** — ")), None)
        if overall and any(t.kind == "hotel_comparison" for t in tables):
            # Keep the protected finding verbatim, including any uncertainty.
            output.remove(overall)
            output.append(overall.replace("**Overall value** — ", "**Bottom line:** ", 1))
        elif all(t.kind == "costs" for t in tables):
            output.append("**Bottom line:** Use these estimates for planning, not as confirmed booking prices.")
    return "\n\n".join(output), AdvisorPresentation(tables=tables)


def compact_table_framing(answer, tables):
    """Drop only an empty introductory sentence before a matching exact table.

    Never shorten a claim, price, warning, required question or table row.
    Unsupported layouts stay unchanged.
    """
    if not tables or any(answer.count(t.markdown()) != 1 for t in tables):
        return answer
    blocks = answer.split("\n\n")
    if len(blocks) < 2 or blocks[1] != tables[0].markdown():
        return answer
    empty_leads = {
        "destinations": {"Here are your options.", "Here are the options."},
        "hotels": {"Here are your options.", "Here are the options.", "Here are the hotel options."},
        "hotel_comparison": {"Here is the comparison."},
        "itinerary": {"Here is your itinerary."},
        "costs": {"Here is the cost breakdown.", "Here is the estimated cost breakdown."},
    }
    if blocks[0] in empty_leads.get(tables[0].kind, set()):
        return "\n\n".join(blocks[1:])
    return answer


def table_markers(tables):
    return {f"[[TABLE_{i}]]": table.markdown() for i, table in enumerate(tables, 1)}


def restore_tables(answer, fixed_tables):
    """Require each marker once, on a standalone line, in original order."""
    if not fixed_tables:
        if "[[TABLE_" in answer:
            raise ValueError("invalid_table_marker")
        return answer
    markers = table_markers(fixed_tables)
    if re.findall(r"\[\[TABLE_\d+\]\]", answer) != list(markers):
        raise ValueError("invalid_table_marker")
    # A second generated markdown table could contradict the fixed values.
    if re.search(r"(?m)^\s*\|.*\|\s*$", answer):
        raise ValueError("invalid_table_marker")
    for key, value in markers.items():
        if key not in answer.splitlines():
            raise ValueError("invalid_table_marker")
        answer = answer.replace(key, value)
    if "[[TABLE_" in answer:
        raise ValueError("invalid_table_marker")
    return answer