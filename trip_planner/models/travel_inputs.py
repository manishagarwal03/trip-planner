"""Data contracts for travel research, independent of execution order."""

from pydantic import Field

from trip_planner.models.common import DomainModel
from trip_planner.models.discovery import DestinationCandidate
from trip_planner.models.task_input import TaskInput
from trip_planner.models.transportation import (
    ConstraintEvaluation,
    TransportationOption,
)
from trip_planner.models.trip import TripRequest


class ResearchNotes(DomainModel):
    """Supporting provisional findings, regardless of their source."""

    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unresolved_requirements: list[str] = Field(default_factory=list)


class DestinationDiscoveryInput(TaskInput):
    trip_request: TripRequest
    previously_considered: list[str] = Field(default_factory=list)


class PrimaryTransportationInput(TaskInput):
    trip_request: TripRequest
    candidates: list[DestinationCandidate] = Field(min_length=1)
    research_notes: ResearchNotes = Field(default_factory=ResearchNotes)


class LocalTransportationOption(DomainModel):
    """Transport details and constraint findings, without ranking scores."""

    option: TransportationOption
    constraints: list[ConstraintEvaluation] = Field(default_factory=list)


class LocalPrimaryTransportationContext(DomainModel):
    """Only primary transportation information useful for local mobility."""

    evaluated_options: list[LocalTransportationOption] = Field(min_length=1)
    onward_transfer_summary: str | None = None
    estimated_onward_transfer_hours: float | None = Field(default=None, ge=0)
    considerations: list[str] = Field(default_factory=list)


class LocalTransportationCandidate(DomainModel):
    candidate: DestinationCandidate
    primary_transportation: LocalPrimaryTransportationContext


class LocalTransportationInput(TaskInput):
    trip_request: TripRequest
    destinations: list[LocalTransportationCandidate] = Field(min_length=1)
    research_notes: ResearchNotes = Field(default_factory=ResearchNotes)