import pytest

from trip_planner.models.trip import (
    TripRequest,
    TravellerGroup,
    TripConstraints,
)

from trip_planner.models.discovery import (
    DestinationCandidate,
    DestinationDiscoveryResult,
    CandidateRejectionReason,
)

from trip_planner.services.candidate_validation import (
    validate_candidates,
)


@pytest.fixture
def request_data() -> TripRequest:

    return TripRequest(
        origin="Dubai",
        duration_days=5,

        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),

        constraints=TripConstraints(
            excluded_countries=[
                "Oman",
                "United Arab Emirates",
            ],
        ),
    )


def candidate(
    city: str,
    country: str,
) -> DestinationCandidate:

    return DestinationCandidate(
        city_or_region=city,
        country=country,
        suitability_rationale="Suitable family destination",
        relevant_experiences=["Nature"],
        feasibility_questions=["Flight availability"],
    )


def test_accept_eligible_candidate(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Tbilisi", "Georgia"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.accepted_count == 1
    assert result.rejected_count == 0


def test_reject_excluded_country(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Muscat", "Oman"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.accepted_count == 0
    assert result.rejected_count == 1

    assert result.rejected_candidates[0].reason == (
        CandidateRejectionReason.EXCLUDED_COUNTRY
    )


def test_country_matching_is_case_insensitive(
    request_data,
):

    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Muscat", "  OMAN  "),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.rejected_count == 1


def test_country_alias_is_excluded(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Abu Dhabi", "UAE"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.rejected_count == 1


def test_duplicate_destinations(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Tbilisi", "Georgia"),
            candidate("TBILISI", "georgia"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.accepted_count == 1
    assert result.rejected_count == 1

    assert result.rejected_candidates[0].reason == (
        CandidateRejectionReason.DUPLICATE_DESTINATION
    )


def test_different_cities_in_same_country(
    request_data,
):

    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Tbilisi", "Georgia"),
            candidate("Batumi", "Georgia"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.accepted_count == 2


def test_maximum_candidate_limit(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Tbilisi", "Georgia"),
            candidate("Yerevan", "Armenia"),
            candidate("Baku", "Azerbaijan"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
        max_candidates=2,
    )

    assert result.accepted_count == 2
    assert result.rejected_count == 1

    assert result.rejected_candidates[0].reason == (
        CandidateRejectionReason.CANDIDATE_LIMIT_EXCEEDED
    )


def test_exclusions_do_not_consume_candidate_limit(
    request_data,
):

    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Muscat", "Oman"),
            candidate("Tbilisi", "Georgia"),
            candidate("Yerevan", "Armenia"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
        max_candidates=2,
    )

    assert result.accepted_count == 2
    assert result.rejected_count == 1


def test_empty_discovery_result(request_data):
    discovery = DestinationDiscoveryResult()

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.total_candidates == 0
    assert result.accepted_count == 0
    assert result.rejected_count == 0


def test_all_candidates_rejected(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Muscat", "Oman"),
            candidate("Abu Dhabi", "UAE"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert result.accepted_count == 0
    assert result.rejected_count == 2


def test_preserves_candidate_order(request_data):
    discovery = DestinationDiscoveryResult(
        candidates=[
            candidate("Yerevan", "Armenia"),
            candidate("Muscat", "Oman"),
            candidate("Tbilisi", "Georgia"),
        ]
    )

    result = validate_candidates(
        request_data,
        discovery,
    )

    assert [
        item.city_or_region
        for item in result.accepted_candidates
    ] == ["Yerevan", "Tbilisi"]


def test_invalid_candidate_limit(request_data):
    with pytest.raises(ValueError):

        validate_candidates(
            request_data,
            DestinationDiscoveryResult(),
            max_candidates=0,
        )