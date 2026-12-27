from trip_planner.models.specialist import Finding, SpecialistReport
from enum import StrEnum
from typing import Literal
from pydantic import Field, model_validator
from trip_planner.models.common import DomainModel, Money

class TransportationMode(StrEnum):
    FLIGHT = "flight"
    TRAIN = "train"
    BUS = "bus"
    FERRY = "ferry"
    SELF_DRIVE = "self_drive"
    PRIVATE_TRANSFER = "private_transfer"
    TAXI = "taxi"
    RIDE_HAILING = "ride_hailing"
    METRO = "metro"
    TRAM = "tram"
    WALKING = "walking"
    OTHER = "other"

class ConstraintStatus(StrEnum):
    SATISFIED = "satisfied"
    VIOLATED = "violated"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ConvenienceLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EstimatedCostRange(DomainModel):
    minimum: Money
    maximum: Money

    basis: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_range(self):
        if self.minimum.currency != self.maximum.currency:
            raise ValueError(
                "Cost range currencies must match"
            )

        if self.minimum.amount > self.maximum.amount:
            raise ValueError(
                "Minimum cost cannot exceed maximum cost"
            )

        return self


class TransportationOption(DomainModel):
    cost_evidence_ids: list[str] = Field(default_factory=list)
    flight_duration_evidence_ids: list[str] = Field(default_factory=list)
    nonstop_evidence_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    mode: TransportationMode
    departure_hub: str = Field(min_length=1)
    arrival_hub: str = Field(min_length=1)
    description: str = Field(min_length=1)

    estimated_outbound_hours: float | None = Field(
        default=None,
        gt=0,
    )

    estimated_return_hours: float | None = Field(
        default=None,
        gt=0,
    )

    estimated_max_flight_segment_hours: float | None = Field(
        default=None,
        gt=0,
    )

    estimated_door_to_door_hours: float | None = Field(
        default=None,
        gt=0,
    )

    nonstop: bool | None = None

    estimated_round_trip_group_cost: (
        EstimatedCostRange | None
    ) = None

    convenience: ConvenienceLevel
    advantages: list[str] = Field(
        default_factory=list
    )

    disadvantages: list[str] = Field(
        default_factory=list
    )

    verification_requirements: list[str] = Field(
        default_factory=list
    )


class PrimaryTransportationAssessment(DomainModel):
    city_or_region: str = Field(min_length=1)
    country: str = Field(min_length=1)
    options: list[TransportationOption] = Field(
        default_factory=list
    )

    onward_transfer_summary: str | None = None
    estimated_onward_transfer_hours: float | None = Field(
        default=None,
        ge=0,
    )

    considerations: list[str] = Field(
        default_factory=list
    )


class PrimaryTransportationResult(DomainModel):
    assessments: list[
        PrimaryTransportationAssessment
    ] = Field(default_factory=list)

    unresolved_requirements: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )


class ConstraintEvaluation(DomainModel):
    constraint: str
    status: ConstraintStatus
    explanation: str
    estimated_conflict: bool = False


class EvaluatedTransportationOption(DomainModel):
    option: TransportationOption
    constraints: list[ConstraintEvaluation] = Field(
        default_factory=list
    )

    provisional_score: float = Field(
        ge=0,
        le=100,
    )


class EvaluatedDestination(DomainModel):
    assessment: PrimaryTransportationAssessment

    evaluated_options: list[
        EvaluatedTransportationOption
    ] = Field(default_factory=list)

    provisional_score: float = Field(
        ge=0,
        le=100,
    )

    shortlist_eligible: bool
    evidence_status: Literal["not_assessed", "provisionally_eligible", "estimated_conflict", "insufficient_evidence"] = "not_assessed"


class TransportationValidationResult(DomainModel):
    evaluated_destinations: list[
        EvaluatedDestination
    ] = Field(default_factory=list)

    shortlisted_destinations: list[
        EvaluatedDestination
    ] = Field(default_factory=list)

    warnings: list[str] = Field(
        default_factory=list
    )


class LocalMobilityOption(DomainModel):
    evidence_ids: list[str] = Field(default_factory=list)
    mode: TransportationMode
    description: str = Field(min_length=1)
    convenience: ConvenienceLevel

    advantages: list[str] = Field(
        default_factory=list
    )

    disadvantages: list[str] = Field(
        default_factory=list
    )


class RegionalJourney(DomainModel):
    evidence_ids: list[str] = Field(default_factory=list)
    origin: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    recommended_mode: TransportationMode

    estimated_duration_hours: float | None = Field(
        default=None,
        gt=0,
    )

    estimated_distance_km: float | None = Field(
        default=None,
        gt=0,
    )

    considerations: list[str] = Field(
        default_factory=list
    )


class LocalTransportationAssessment(DomainModel):
    evidence_ids: list[str] = Field(default_factory=list)
    city_or_region: str = Field(min_length=1)
    country: str = Field(min_length=1)

    mobility_options: list[
        LocalMobilityOption
    ] = Field(default_factory=list)

    regional_journeys: list[
        RegionalJourney
    ] = Field(default_factory=list)

    recommended_mobility_strategy: str = Field(
        min_length=1
    )

    accommodation_base_strategy: str | None = None

    self_drive_considerations: list[str] = Field(
        default_factory=list
    )

    restrictions: list[str] = Field(
        default_factory=list
    )

    safety_and_accessibility: list[str] = Field(
        default_factory=list
    )

    estimated_group_ground_cost: (
        EstimatedCostRange | None
    ) = None

    verification_requirements: list[str] = Field(
        default_factory=list
    )


class LocalTransportationResult(DomainModel):
    assessments: list[
        LocalTransportationAssessment
    ] = Field(default_factory=list)

    unresolved_requirements: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

class TransportationReport(SpecialistReport):
    """Populate only the parts relevant to the current user's question."""
    report_type: Literal["transport"] = "transport"
    primary_options: list[TransportationOption] = Field(default_factory=list)
    local_mobility_options: list[LocalMobilityOption] = Field(default_factory=list)
    regional_journeys: list[RegionalJourney] = Field(default_factory=list)
    restrictions: list[Finding] = Field(default_factory=list)