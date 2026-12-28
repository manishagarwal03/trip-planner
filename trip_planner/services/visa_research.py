"""Small evidence-only visa experiment using the existing Tavily services."""
from trip_planner.services.visa_authority import authority_domains, official_entry_source
from trip_planner.services.web_search import search_web, WebSearchError
from trip_planner.services.web_extract import extract_web, WebExtractError

def research_visa_sources(destination: str, nationality: str,
                          residence_country: str = "", residence_status: str = "") -> dict:
    """Retrieve official excerpts, not an eligibility decision.

    At most one search and one extraction of up to two discovered sources.
    Pass only general nationality/residence categories, never document identifiers.
    """
    domains = authority_domains(destination)
    result = {"status": "unresolved", "destination": destination,
              "authority_domains": list(domains), "search_calls": 0,
              "extract_calls": 0, "sources": [],
              "limitations": ["Source retrieval only; check applicability, validity and current rules with the destination authority."]}
    if not domains:
        result["limitations"].append("Destination authority has not been reviewed.")
        return result
    focus = " ".join(part for part in (
        destination, "tourist entry visa requirements", nationality, "passport",
        residence_country, residence_status, "residence permit exemption conditions"
    ) if part)
    if len(focus) > 400:
        raise ValueError("Use concise country and residence categories (maximum 400 query characters).")
    result["search_calls"] = 1
    try:
        response = search_web(focus, max_results=5, include_domains=domains)
    except WebSearchError as exc:
        result["limitations"].append(str(exc))
        return result
    urls = list(dict.fromkeys(str(item.url) for item in response.results
                            if official_entry_source(str(item.url), destination)))[:2]
    if not urls:
        result["limitations"].append("No reviewed authority URL returned by search.")
        return result
    result["extract_calls"] = 1
    try:
        extracted = extract_web(urls, focus)
    except WebExtractError as exc:
        result["limitations"].append(str(exc))
        return result
    for page in extracted.results:
        if (str(page.url) not in urls or not official_entry_source(str(page.url), destination)
                or not page.content.strip()):
            continue
        result["sources"].append({
            "url": str(page.url), "retrieved_at": extracted.retrieved_at.isoformat(),
            "content": page.content[:3000],
            "truncated": page.truncated or len(page.content) > 3000,
        })
    if result["sources"]:
        result["status"] = "sources_retrieved"
    else:
        result["limitations"].append("No usable official excerpts returned.")
    if extracted.failed_results:
        result["limitations"].append("One or more pages could not be extracted.")
    return result