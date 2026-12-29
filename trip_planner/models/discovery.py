from typing import Literal
from pydantic import AliasChoices
from trip_planner.models.specialist import SpecialistReport
from enum import StrEnum
from pydantic import Field
from trip_planner.models.common import DomainModel

class DestinationCandidate(DomainModel):
    evidence_ids: list[str] = Field(default_factory=list)
    city_or_region: str = Field(min_length=1)
    country: str = Field(min_length=1)
    suitability_rationale: str = Field(min_length=1)
    relevant_experiences: list[str] = Field(
        default_factory=list
    )

    feasibility_questions: list[str] = Field(
        default_factory=list
    )


class DestinationDiscoveryResult(DomainModel):
    candidates: list[DestinationCandidate] = Field(
        default_factory=list
    )

    unresolved_requirements: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

class CandidateRejectionReason(StrEnum):
    EXCLUDED_COUNTRY = "excluded_country"
    DUPLICATE_DESTINATION = "duplicate_destination"
    CANDIDATE_LIMIT_EXCEEDED = "candidate_limit_exceeded"

class RejectedCandidate(DomainModel):
    candidate: DestinationCandidate
    reason: CandidateRejectionReason
    explanation: str = Field(min_length=1)


class CandidateValidationResult(DomainModel):
    accepted_candidates: list[DestinationCandidate] = Field(
        default_factory=list
    )

    rejected_candidates: list[RejectedCandidate] = Field(
        default_factory=list
    )

    @property
    def total_candidates(self) -> int:
        return (
            len(self.accepted_candidates)
            + len(self.rejected_candidates)
        )

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_candidates)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_candidates)

# Conversational output reuses the original candidate contract, including
# experiences and feasibility questions. Legacy discovery remains unchanged.


class DiscoveryOption(DestinationCandidate):
    suitability_rationale: str = Field(
        min_length=1,
        validation_alias=AliasChoices("suitability_rationale", "rationale"),
    )
    estimated_max_flight_hours: float | None = Field(default=None, gt=0)
    nonstop: bool | None = None
    estimated_drive_hours: float | None = Field(default=None, gt=0)
    drive_evidence_ids: list[str] = Field(default_factory=list)
    comparison_rationale: str | None = None
    duration_evidence_ids: list[str] = Field(default_factory=list)
    nonstop_evidence_ids: list[str] = Field(default_factory=list)

    @property
    def rationale(self) -> str:
        """Compatibility with the v1/v2 conversational API."""
        return self.suitability_rationale


class DiscoveryReport(SpecialistReport):
    report_type: Literal["discovery"] = "discovery"
    candidates: list[DiscoveryOption] = Field(default_factory=list)