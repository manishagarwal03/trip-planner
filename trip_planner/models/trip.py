from datetime import date

from pydantic import Field, model_validator

from trip_planner.models.common import (
    DomainModel,
    Money,
    TravelStyle,
    TripPriority,
)


class TravellerGroup(DomainModel):
    adults: int = Field(ge=1)

    children_ages: list[int] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_children_ages(self):
        if any(
            age < 0 or age > 17
            for age in self.children_ages
        ):
            raise ValueError(
                "Children ages must be between 0 and 17"
            )

        return self

    @property
    def children(self) -> int:
        return len(self.children_ages)

    @property
    def total_travellers(self) -> int:
        return self.adults + self.children


class TripConstraints(DomainModel):
    max_flight_hours: float | None = Field(
        default=None,
        gt=0,
    )

    direct_flights_only: bool = False

    total_budget: Money | None = None
    excluded_countries: list[str] = Field(
        default_factory=list,
    )


class TripPreferences(DomainModel):
    travel_style: TravelStyle | None = None
    priority: TripPriority | None = None
    preferred_activities: list[str] = Field(
        default_factory=list,
    )

    dietary_preferences: list[str] = Field(
        default_factory=list,
    )

    preferred_countries: list[str] = Field(
        default_factory=list,
    )

    direct_flights_preferred: bool | None = None


class TripRequest(DomainModel):
    origin: str = Field(min_length=1)
    destination: str | None = None
    duration_days: int = Field(ge=1)
    start_date: date | None = None
    travellers: TravellerGroup

    constraints: TripConstraints = Field(
        default_factory=TripConstraints,
    )

    preferences: TripPreferences = Field(
        default_factory=TripPreferences,
    )

    assumptions: list[str] = Field(
        default_factory=list,
    )

    unresolved_requirements: list[str] = Field(
        default_factory=list,
    )