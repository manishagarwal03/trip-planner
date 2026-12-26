import json

import pytest
from pydantic import ValidationError

from trip_planner.models.discovery import DestinationCandidate
from trip_planner.models.travel_inputs import (
    DestinationDiscoveryInput,
    LocalPrimaryTransportationContext,
    LocalTransportationCandidate,
    LocalTransportationInput,
    LocalTransportationOption,
    PrimaryTransportationInput,
    ResearchNotes,
)
from trip_planner.models.transportation import (
    ConstraintEvaluation,
    ConstraintStatus,
    ConvenienceLevel,
    TransportationMode,
    TransportationOption,
)
from trip_planner.models.trip import TravellerGroup, TripRequest


@pytest.fixture
def trip():
    return TripRequest(
        origin="Dubai",
        duration_days=5,
        travellers=TravellerGroup(adults=2),
    )


@pytest.fixture
def candidate():
    return DestinationCandidate(
        city_or_region="Tbilisi",
        country="Georgia",
        suitability_rationale="Mountain region and heritage",
        feasibility_questions=["Airport transfers"],
    )


@pytest.fixture
def local_candidate(candidate):
    return LocalTransportationCandidate(
        candidate=candidate,
        primary_transportation=LocalPrimaryTransportationContext(
            evaluated_options=[LocalTransportationOption(
                option=TransportationOption(
                    mode=TransportationMode.FLIGHT,
                    departure_hub="DXB",
                    arrival_hub="TBS",
                    description="Provisional connection",
                    convenience=ConvenienceLevel.HIGH,
                ),
                constraints=[ConstraintEvaluation(
                    constraint="direct_flights_only",
                    status=ConstraintStatus.UNKNOWN,
                    explanation="Flight schedule requires verification",
                )],
            )],
            onward_transfer_summary="Airport to city centre",
        ),
    )


def test_discovery_input_round_trip(trip):
    task_input = DestinationDiscoveryInput(trip_request=trip)
    payload = task_input.to_crew_inputs()
    assert set(payload) == {"task_input"}
    assert DestinationDiscoveryInput.model_validate_json(
        payload["task_input"]
    ) == task_input


def test_primary_input_round_trip(trip, candidate):
    task_input = PrimaryTransportationInput(
        trip_request=trip,
        candidates=[candidate],
        research_notes=ResearchNotes(
            assumptions=["Provisional information"],
            limitations=["No live schedules"],
            unresolved_requirements=["Travel dates"],
        ),
    )
    assert PrimaryTransportationInput.model_validate_json(
        task_input.to_crew_inputs()["task_input"]
    ) == task_input


def test_local_input_round_trip(trip, local_candidate):
    task_input = LocalTransportationInput(
        trip_request=trip, destinations=[local_candidate]
    )
    payload = task_input.to_crew_inputs()
    assert LocalTransportationInput.model_validate_json(
        payload["task_input"]
    ) == task_input
    option = json.loads(payload["task_input"])["destinations"][0][
        "primary_transportation"
    ]["evaluated_options"][0]
    assert option["option"]["arrival_hub"] == "TBS"
    assert option["constraints"][0]["status"] == "unknown"
    assert "provisional_score" not in payload["task_input"]
    assert "shortlisted" not in payload["task_input"]


@pytest.mark.parametrize("model, field", [
    (PrimaryTransportationInput, "candidates"),
    (LocalTransportationInput, "destinations"),
])
def test_empty_lists_are_invalid(trip, model, field):
    with pytest.raises(ValidationError):
        model(trip_request=trip, **{field: []})


@pytest.mark.parametrize("model", [
    DestinationDiscoveryInput, PrimaryTransportationInput, LocalTransportationInput,
])
def test_trip_request_is_required(model):
    with pytest.raises(ValidationError):
        model()


def test_unknown_fields_are_rejected(trip, candidate):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PrimaryTransportationInput(
            trip_request=trip, candidates=[candidate], full_flow_state={}
        )


def test_revalidation_prevents_invalid_mutations_at_kickoff(trip, candidate):
    task_input = PrimaryTransportationInput(trip_request=trip, candidates=[candidate])
    task_input.candidates.clear()
    with pytest.raises(ValidationError):
        task_input.to_crew_inputs()


def test_empty_primary_options_are_invalid():
    with pytest.raises(ValidationError):
        LocalPrimaryTransportationContext(evaluated_options=[])


def test_notes_are_not_shared_between_instances(trip, candidate):
    first = PrimaryTransportationInput(trip_request=trip, candidates=[candidate])
    second = PrimaryTransportationInput(trip_request=trip, candidates=[candidate])
    first.research_notes.assumptions.append("First request only")
    assert second.research_notes.assumptions == []