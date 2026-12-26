
import pytest

from trip_planner.models.common import (
    Money,
    TripPriority,
)

from trip_planner.models.trip import (
    TripRequest,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
)

from trip_planner.models.discovery import (
    DestinationCandidate,
)

from trip_planner.models.transportation import (
    TransportationMode,
    ConstraintStatus,
    ConvenienceLevel,
    EstimatedCostRange,
    TransportationOption,
    PrimaryTransportationAssessment,
    PrimaryTransportationResult,
)

from trip_planner.services.transportation_validation import (
    evaluate_flight_duration,
    evaluate_direct_flight,
    evaluate_transportation_budget,
    evaluate_option,
    validate_transportation,
)


@pytest.fixture
def request_data():

    return TripRequest(
        origin="Dubai",
        duration_days=5,
        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),
        constraints=TripConstraints(
            max_flight_hours=4,
            direct_flights_only=True,
            total_budget=Money(
                amount=12000,
                currency="AED",
            ),
        ),
        preferences=TripPreferences(
            priority=TripPriority.TRAVEL_CONVENIENCE,
            direct_flights_preferred=True,
        ),
    )


def make_candidate(
    city="Tbilisi",
    country="Georgia",
):

    return DestinationCandidate(
        city_or_region=city,
        country=country,
        suitability_rationale="Family destination",
    )


def make_option(
    flight_hours=3.5,
    nonstop=True,
    journey_hours=6,
    minimum_cost=3000,
    maximum_cost=5000,
    mode=TransportationMode.FLIGHT,
    convenience=ConvenienceLevel.HIGH,
):

    return TransportationOption(
        mode=mode,
        departure_hub="Dubai",
        arrival_hub="Destination airport",
        description="Provisional transportation option",
        estimated_outbound_hours=flight_hours,
        estimated_return_hours=flight_hours,
        estimated_max_flight_segment_hours=(
            flight_hours
            if mode == TransportationMode.FLIGHT
            else None
        ),
        estimated_door_to_door_hours=journey_hours,
        nonstop=nonstop,
        convenience=convenience,
        estimated_round_trip_group_cost=EstimatedCostRange(
            minimum=Money(
                amount=minimum_cost,
                currency="AED",
            ),
            maximum=Money(
                amount=maximum_cost,
                currency="AED",
            ),
            basis="Round-trip cost for complete group",
        ),
    )


def make_assessment(
    city="Tbilisi",
    country="Georgia",
    options=None,
):

    return PrimaryTransportationAssessment(
        city_or_region=city,
        country=country,
        options=(
            options
            if options is not None
            else [make_option()]
        ),
    )


def test_estimated_flight_duration_is_unknown(
    request_data,
):

    evaluation = evaluate_flight_duration(
        request_data,
        make_option(flight_hours=3.5),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert not evaluation.estimated_conflict


def test_estimated_flight_duration_conflict(
    request_data,
):

    evaluation = evaluate_flight_duration(
        request_data,
        make_option(flight_hours=5),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert evaluation.estimated_conflict


def test_missing_flight_duration(request_data):

    evaluation = evaluate_flight_duration(
        request_data,
        make_option(flight_hours=None),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert not evaluation.estimated_conflict


def test_nonstop_estimate_is_not_verified(
    request_data,
):

    evaluation = evaluate_direct_flight(
        request_data,
        make_option(nonstop=True),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert not evaluation.estimated_conflict


def test_connecting_flight_conflict(request_data):

    evaluation = evaluate_direct_flight(
        request_data,
        make_option(nonstop=False),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert evaluation.estimated_conflict


def test_ground_transport_flight_constraints(
    request_data,
):

    option = make_option(
        mode=TransportationMode.TRAIN,
        nonstop=None,
    )

    duration = evaluate_flight_duration(
        request_data,
        option,
    )

    direct = evaluate_direct_flight(
        request_data,
        option,
    )

    assert duration.status == (
        ConstraintStatus.NOT_APPLICABLE
    )

    assert direct.status == (
        ConstraintStatus.NOT_APPLICABLE
    )


def test_transportation_cost_within_budget_is_unknown(
    request_data,
):

    evaluation = evaluate_transportation_budget(
        request_data,
        make_option(),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert not evaluation.estimated_conflict


def test_transportation_cost_exceeds_budget(
    request_data,
):

    evaluation = evaluate_transportation_budget(
        request_data,
        make_option(
            minimum_cost=13000,
            maximum_cost=15000,
        ),
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert evaluation.estimated_conflict


def test_currency_mismatch_remains_unknown(
    request_data,
):

    option = make_option()

    option.estimated_round_trip_group_cost = (
        EstimatedCostRange(
            minimum=Money(
                amount=3000,
                currency="USD",
            ),
            maximum=Money(
                amount=5000,
                currency="USD",
            ),
            basis="Estimated group cost",
        )
    )

    evaluation = evaluate_transportation_budget(
        request_data,
        option,
    )

    assert evaluation.status == ConstraintStatus.UNKNOWN

    assert not evaluation.estimated_conflict


def test_invalid_cost_range():

    with pytest.raises(ValueError):

        EstimatedCostRange(
            minimum=Money(
                amount=5000,
                currency="AED",
            ),
            maximum=Money(
                amount=3000,
                currency="AED",
            ),
            basis="Invalid estimate",
        )


def test_cost_range_currency_mismatch():

    with pytest.raises(ValueError):

        EstimatedCostRange(
            minimum=Money(
                amount=3000,
                currency="USD",
            ),
            maximum=Money(
                amount=5000,
                currency="AED",
            ),
            basis="Invalid estimate",
        )


def test_shorter_journey_scores_higher(
    request_data,
):

    short = evaluate_option(
        request_data,
        make_option(journey_hours=5),
    )

    long = evaluate_option(
        request_data,
        make_option(journey_hours=10),
    )

    assert (
        short.provisional_score
        > long.provisional_score
    )


def test_lower_cost_scores_higher(
    request_data,
):

    cheaper = evaluate_option(
        request_data,
        make_option(
            minimum_cost=2000,
            maximum_cost=3000,
        ),
    )

    expensive = evaluate_option(
        request_data,
        make_option(
            minimum_cost=6000,
            maximum_cost=8000,
        ),
    )

    assert (
        cheaper.provisional_score
        > expensive.provisional_score
    )


def test_high_convenience_scores_higher(
    request_data,
):

    high = evaluate_option(
        request_data,
        make_option(
            convenience=ConvenienceLevel.HIGH,
        ),
    )

    low = evaluate_option(
        request_data,
        make_option(
            convenience=ConvenienceLevel.LOW,
        ),
    )

    assert (
        high.provisional_score
        > low.provisional_score
    )


def test_shortlist_limit(request_data):

    candidates = [
        make_candidate("Tbilisi", "Georgia"),
        make_candidate("Yerevan", "Armenia"),
        make_candidate("Baku", "Azerbaijan"),
    ]

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment("Tbilisi", "Georgia"),
            make_assessment("Yerevan", "Armenia"),
            make_assessment("Baku", "Azerbaijan"),
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=candidates,
        transportation=transportation,
        shortlist_size=2,
    )

    assert len(result.evaluated_destinations) == 3

    assert len(result.shortlisted_destinations) == 2


def test_estimated_conflict_not_shortlisted(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment(
                options=[
                    make_option(flight_hours=5),
                ]
            )
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert len(result.evaluated_destinations) == 1

    assert len(result.shortlisted_destinations) == 0

    assert result.warnings


def test_alternative_option_preserves_destination(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment(
                options=[
                    make_option(flight_hours=5),
                    make_option(flight_hours=3),
                ]
            )
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert len(result.shortlisted_destinations) == 1

    assert len(
        result.evaluated_destinations[0]
        .evaluated_options
    ) == 2


def test_unexpected_destination_ignored(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment("Muscat", "Oman"),
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert not result.evaluated_destinations

    assert not result.shortlisted_destinations

    assert result.warnings


def test_duplicate_assessment_ignored(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment(),
            make_assessment(),
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert len(result.evaluated_destinations) == 1

    assert result.warnings


def test_missing_assessment_reported(
    request_data,
):

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=PrimaryTransportationResult(),
    )

    assert not result.evaluated_destinations

    assert any(
        "Missing transportation assessment" in warning
        for warning in result.warnings
    )


def test_empty_options_not_shortlisted(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment(options=[]),
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert len(result.evaluated_destinations) == 1

    assert not result.shortlisted_destinations


def test_destination_matching_normalized(
    request_data,
):

    transportation = PrimaryTransportationResult(
        assessments=[
            make_assessment(
                "TBILISI",
                "georgia",
            ),
        ]
    )

    result = validate_transportation(
        request=request_data,
        candidates=[make_candidate()],
        transportation=transportation,
    )

    assert len(result.shortlisted_destinations) == 1


def test_invalid_shortlist_size(request_data):

    with pytest.raises(ValueError):

        validate_transportation(
            request=request_data,
            candidates=[],
            transportation=PrimaryTransportationResult(),
            shortlist_size=0,
        )