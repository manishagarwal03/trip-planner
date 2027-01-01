"""Conservative source-backed origin-country resolution for discovery only."""
import re
from trip_planner.services.country_names import exact_country_name
from trip_planner.services.candidate_validation import normalize_country


def researched_origin_country(ctx, session):
    """Accept only an explicit origin-country qualification in retrieved text.

    No candidate-country inference, geocoding guesses, or user identity
    inference. Conflicting matches stay unresolved. Text is transient and
    never included in state, metrics, exports or synthesis.
    """
    if not ctx.travel_scope or ctx.origin_country or not ctx.origin:
        return None, []
    city = ctx.origin.split(",")[0].strip()
    if not city or len(city) > 100:
        return None, []
    # Exact city followed by a comma or "in", then a recognized country;
    # also accept a single explicitly separated region (City, State, Country).
    pattern = re.compile(r"(?<!\w)" + re.escape(city) +
                         r"(?:\s*,\s*|\s+in\s+)([^\n.!?;:]{1,100})", re.I)
    matches = {}
    for ref, text in getattr(session, "discovery_geography_text", {}).items():
        if ref not in session.evidence or session.evidence[ref].kind not in {"search", "extract"}:
            continue
        for m in pattern.finditer(text):
            parts = m.group(1).split(",")
            for index, part in enumerate(parts[:2]):
                if index and (exact_country_name(parts[0].strip())
                              or not re.fullmatch(r"[\w -]{1,35}", parts[0].strip())
                              or re.search(r"\b(?:to|from|near|and|or)\b", parts[0], re.I)):
                    break
                words = part.strip().split()
                for size in range(min(6, len(words)), 0, -1):
                    country = exact_country_name(" ".join(words[:size]))
                    if country:
                        if size < len(words) and words[size].casefold() in {"or", "and", "/"}:
                            break
                        key = normalize_country(country)
                        matches.setdefault(key, (country, []))[1].append(ref)
                        break
                # A country in the first qualifier precludes a second guess.
                if index == 0 and any(exact_country_name(" ".join(words[:n]))
                                      for n in range(1, min(6, len(words)) + 1)):
                    break
    if len(matches) != 1:
        return None, []
    country, refs = next(iter(matches.values()))
    return country, list(dict.fromkeys(refs))
