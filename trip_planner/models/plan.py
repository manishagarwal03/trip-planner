from pydantic import Field

from trip_planner.models.common import DomainModel
from trip_planner.models.trip import TripRequest
from trip_planner.models.destination import (
    DestinationRecommendation,
)


class TripPlan(DomainModel):
    request: TripRequest

    selected_destination: (
        DestinationRecommendation | None
    ) = None

    alternative_destinations: list[
        DestinationRecommendation
    ] = Field(default_factory=list)

    summary: str | None = None
    warnings: list[str] = Field(
        default_factory=list,
    )