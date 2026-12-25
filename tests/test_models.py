from decimal import Decimal

import pytest

from pydantic import ValidationError

from trip_planner.models import (
    Money,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
    TripRequest,
    DestinationRecommendation,
    DestinationRecommendations,
    TripPlan,
)


@pytest.fixture
def trip_request():
    return TripRequest(
        origin="Dubai",
        duration_days=5,
        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),
    )


@pytest.fixture
def destination():
    return DestinationRecommendation(
        city="Tbilisi",
        country="Georgia",
        rationale="Family-friendly destination",
        recommended_activities=["Sightseeing"],
        estimated_flight_hours=3.5,
    )


def test_money():
    money = Money(
        amount="15000.50",
        currency="AED",
    )

    assert money.amount == Decimal("15000.50")


def test_negative_money():
    with pytest.raises(ValidationError):
        Money(amount=-100, currency="AED")


def test_invalid_currency():
    with pytest.raises(ValidationError):
        Money(amount=100, currency="aed")


def test_traveller_count():
    group = TravellerGroup(
        adults=2,
        children_ages=[9, 12],
    )

    assert group.children == 2
    assert group.total_travellers == 4


def test_invalid_child_age():
    with pytest.raises(ValidationError):
        TravellerGroup(
            adults=2,
            children_ages=[18],
        )


def test_invalid_adult_count():
    with pytest.raises(ValidationError):
        TravellerGroup(adults=0)


def test_trip_request(trip_request):
    assert trip_request.origin == "Dubai"
    assert trip_request.duration_days == 5
    assert trip_request.destination is None


def test_invalid_duration():
    with pytest.raises(ValidationError):
        TripRequest(
            origin="Dubai",
            duration_days=0,
            travellers=TravellerGroup(adults=2),
        )


def test_invalid_flight_constraint():
    with pytest.raises(ValidationError):
        TripConstraints(max_flight_hours=-1)


def test_unknown_preferences():
    preferences = TripPreferences()

    assert preferences.priority is None
    assert preferences.direct_flights_preferred is None


def test_invalid_priority():
    with pytest.raises(ValidationError):
        TripPreferences(priority="unknown")


def test_independent_default_lists():
    first = TripPreferences()
    second = TripPreferences()

    first.preferred_activities.append("Hiking")
    assert second.preferred_activities == []


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        TripConstraints(
            max_flight_hours=4,
            unknown_field=True,
        )


def test_assignment_validation(trip_request):
    with pytest.raises(ValidationError):
        trip_request.duration_days = -1


def test_destination(destination):
    assert destination.country == "Georgia"
    assert destination.estimated_flight_hours == 3.5
    assert not destination.estimated_flight_hours_verified


def test_empty_recommendations():
    with pytest.raises(ValidationError):
        DestinationRecommendations(
            recommendations=[],
        )


def test_trip_plan(trip_request, destination):
    plan = TripPlan(
        request=trip_request,
        selected_destination=destination,
    )

    assert plan.selected_destination == destination


def test_json_round_trip(trip_request, destination):
    plan = TripPlan(
        request=trip_request,
        selected_destination=destination,
    )

    serialized = plan.model_dump_json()

    restored = TripPlan.model_validate_json(
        serialized
    )

    assert restored == plan


def test_json_schema():
    schema = (
        DestinationRecommendations.model_json_schema()
    )

    assert "recommendations" in schema["properties"]
    assert "recommendations" in schema["required"]
    assert "DestinationRecommendation" in schema["$defs"]