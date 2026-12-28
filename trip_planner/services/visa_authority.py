"""Destination-specific authority hints; not a database of immigration rules."""
from urllib.parse import urlsplit

from trip_planner.services.candidate_validation import normalize_country

# Reviewed entry/consular portals. Add countries as official sources are reviewed.
# HTTPS host matching alone cannot establish an excerpt's relevance or currency.
AUTHORITIES = {
    "georgia": ("mfa.gov.ge", "geoconsul.gov.ge"),
    "armenia": ("mfa.am",),
    "azerbaijan": ("mfa.gov.az",),
    "jordan": ("moi.gov.jo", "mfa.gov.jo"),
    "india": ("indianvisaonline.gov.in",),
    "united arab emirates": ("u.ae",),
}


def authority_domains(country: str | None) -> tuple[str, ...]:
    return AUTHORITIES.get(normalize_country(country or ""), ())


def official_entry_source(url: str | None, country: str | None) -> bool:
    """Require a reviewed destination authority, not a government-looking URL."""
    try:
        parsed = urlsplit(url or "")
        if parsed.scheme != "https" or parsed.username or parsed.password:
            return False
        if parsed.port not in (None, 443):
            return False
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return any(host == domain or host.endswith("." + domain)
               for domain in authority_domains(country))


def authority_hints() -> str:
    return "\n".join(f"- {country}: {', '.join(domains)}"
                     for country, domains in AUTHORITIES.items())