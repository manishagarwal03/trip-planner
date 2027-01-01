from typing import Literal
from trip_planner.models.specialist import SpecialistReport
from pydantic import Field

from trip_planner.models.common import DomainModel
from trip_planner.models.budget import TripCostItem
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

class ItineraryDay(DomainModel):
    day: int = Field(ge=1, le=90)
    title: str = Field(min_length=1)
    activities: list[str] = Field(default_factory=list)
    transport_notes: str | None = None
    considerations: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class ItineraryReport(SpecialistReport):
    report_type: Literal["itinerary"] = "itinerary"
    days: list[ItineraryDay] = Field(default_factory=list)
    cost_items: list[TripCostItem] = Field(default_factory=list)