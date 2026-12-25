from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DomainModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class TravelStyle(StrEnum):
    FAMILY = "family"
    SOLO = "solo"
    COUPLE = "couple"
    FRIENDS = "friends"
    BUSINESS = "business"


class TripPriority(StrEnum):
    TRAVEL_CONVENIENCE = "travel_convenience"
    BUDGET = "budget"
    EXPERIENCES = "experiences"
    COMFORT = "comfort"
    BALANCED = "balanced"


class Money(DomainModel):
    amount: Decimal = Field(ge=0)

    currency: str = Field(
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )