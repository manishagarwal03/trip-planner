from pydantic import Field

from trip_planner.models.common import DomainModel


class DestinationRecommendation(DomainModel):
    city: str = Field(min_length=1)
    country: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    recommended_activities: list[str] = Field(
        min_length=1,
    )

    estimated_flight_hours: float | None = Field(
        default=None,
        gt=0,
    )

    estimated_flight_hours_verified: bool = False

    considerations: list[str] = Field(
        default_factory=list,
    )


class DestinationRecommendations(DomainModel):
    recommendations: list[
        DestinationRecommendation
    ] = Field(min_length=1)

    assumptions: list[str] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )