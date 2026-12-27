from pydantic import Field
from trip_planner.models.common import DomainModel
from trip_planner.models.trip import TripRequest
from trip_planner.models.research import ResearchEvidence

from trip_planner.models.discovery import (
    DestinationCandidate,
    DestinationDiscoveryResult,
    CandidateValidationResult,
)

from trip_planner.models.transportation import (
    EvaluatedDestination,
    LocalTransportationAssessment,
    PrimaryTransportationResult,
    TransportationValidationResult,
    LocalTransportationResult,
)

class DestinationResearchContext(DomainModel):
    """Validated, cumulative research for one candidate."""

    candidate: DestinationCandidate
    primary_transportation: EvaluatedDestination | None = None
    shortlisted: bool = False
    local_transportation: LocalTransportationAssessment | None = None


class TravelResearchResult(DomainModel):
    request: TripRequest
    evidence: list[ResearchEvidence] = Field(default_factory=list)
    discovery: DestinationDiscoveryResult
    candidate_validation: CandidateValidationResult

    primary_transportation: (
        PrimaryTransportationResult | None
    ) = None

    transportation_validation: (
        TransportationValidationResult | None
    ) = None

    local_transportation: (
        LocalTransportationResult | None
    ) = None

    destinations: list[DestinationResearchContext] = Field(
        default_factory=list
    )

    unresolved_requirements: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )