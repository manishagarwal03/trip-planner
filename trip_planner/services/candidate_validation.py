import unicodedata

from trip_planner.models.discovery import (
    CandidateRejectionReason,
    CandidateValidationResult,
    DestinationDiscoveryResult,
    RejectedCandidate,
)
from trip_planner.models.trip import TripRequest

COUNTRY_ALIASES = {
    "uae": "united arab emirates",
    "u.a.e.": "united arab emirates",
    "ksa": "saudi arabia",
    "kingdom of saudi arabia": "saudi arabia",
    "uk": "united kingdom",
    "usa": "united states",
    "united states of america": "united states",
    "türkiye": "turkey",
}


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        value,
    )

    return " ".join(
        normalized.casefold().split()
    )


def normalize_country(country: str) -> str:
    normalized = normalize_text(country)
    return COUNTRY_ALIASES.get(
        normalized,
        normalized,
    )

def validate_candidates(
    request: TripRequest,
    discovery: DestinationDiscoveryResult,
    max_candidates: int = 10,
) -> CandidateValidationResult:

    if max_candidates < 1:
        raise ValueError(
            "max_candidates must be greater than zero"
        )

    excluded_countries = {
        normalize_country(country)
        for country in request.constraints.excluded_countries
    }

    accepted = []
    rejected = []

    seen_destinations: set[tuple[str, str]] = set()
    for candidate in discovery.candidates:
        country = normalize_country(
            candidate.country
        )

        destination_key = (
            normalize_text(candidate.city_or_region),
            country,
        )

        if country in excluded_countries:
            rejected.append(
                RejectedCandidate(
                    candidate=candidate,
                    reason=(
                        CandidateRejectionReason.EXCLUDED_COUNTRY
                    ),
                    explanation=(
                        f"{candidate.country} is explicitly "
                        "excluded by the traveller."
                    ),
                )
            )

            continue

        if destination_key in seen_destinations:
            rejected.append(
                RejectedCandidate(
                    candidate=candidate,
                    reason=(
                        CandidateRejectionReason
                        .DUPLICATE_DESTINATION
                    ),
                    explanation=(
                        "An equivalent destination has "
                        "already been accepted."
                    ),
                )
            )

            continue

        if len(accepted) >= max_candidates:
            rejected.append(
                RejectedCandidate(
                    candidate=candidate,
                    reason=(
                        CandidateRejectionReason
                        .CANDIDATE_LIMIT_EXCEEDED
                    ),
                    explanation=(
                        "Maximum accepted candidate "
                        "count has been reached."
                    ),
                )
            )

            continue

        seen_destinations.add(destination_key)
        accepted.append(candidate)

    return CandidateValidationResult(
        accepted_candidates=accepted,
        rejected_candidates=rejected,
    )