import pytest

from pydantic import ValidationError

from trip_planner.config.agent_identity import AgentIdentity
from trip_planner.config.personas.travel import (
    TRAVEL_AGENT_IDENTITY,
)


def test_create_identity():
    identity = AgentIdentity(
        role="Travel Specialist",
        goal="Recommend destinations",
        backstory="Experienced travel researcher",
    )

    assert identity.role == "Travel Specialist"


@pytest.mark.parametrize(
    "field",
    ["role", "goal", "backstory"],
)
def test_empty_identity_field(field):
    data = {
        "role": "Travel Specialist",
        "goal": "Recommend destinations",
        "backstory": "Experienced researcher",
    }

    data[field] = "   "

    with pytest.raises(ValidationError):
        AgentIdentity(**data)


def test_identity_is_immutable():
    identity = AgentIdentity(
        role="Travel Specialist",
        goal="Recommend destinations",
        backstory="Experienced researcher",
    )

    with pytest.raises(ValidationError):
        identity.role = "Hotel Specialist"


def test_identity_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        AgentIdentity(
            role="Travel Specialist",
            goal="Recommend destinations",
            backstory="Experienced researcher",
            unknown_field=True,
        )


def test_default_travel_identity():
    assert TRAVEL_AGENT_IDENTITY.role == (
        "Travel Research and Logistics Specialist"
    )

    assert TRAVEL_AGENT_IDENTITY.goal
    assert TRAVEL_AGENT_IDENTITY.backstory