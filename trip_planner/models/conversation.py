"""In-memory conversational state. No database or shared cache required."""
from datetime import date
from enum import StrEnum
from typing import Annotated

from pydantic import Field, WithJsonSchema, field_validator, model_validator
from trip_planner.models.common import DomainModel
from trip_planner.models.trip import TravellerGroup, TripConstraints, TripPreferences
from trip_planner.models.research import ResearchEvidence
from trip_planner.models.task_input import TaskInput
# Re-exports maintain the v2 import paths for existing scripts and tests.
from trip_planner.models.specialist import Finding, SpecialistReport
from trip_planner.models.discovery import DiscoveryOption, DiscoveryReport
from trip_planner.models.transportation import TransportationReport
from trip_planner.models.hotel import HotelResearchReport
from trip_planner.models.visa import VisaResearchReport
from trip_planner.models.plan import ItineraryReport

Report = Annotated[
    SpecialistReport | TransportationReport | HotelResearchReport |
    VisaResearchReport | ItineraryReport | DiscoveryReport,
    Field(discriminator="report_type"),
]


class PartialTravellerGroup(DomainModel):
    """Unknown headcount or ages are different from zero children."""
    adults: int | None = Field(default=None, ge=1)
    children_count: int | None = Field(default=None, ge=0)
    children_ages: list[Annotated[int, Field(ge=0, le=17)]] | None = None

    @model_validator(mode="after")
    def ages_fit_count(self):
        if (self.children_count is not None and self.children_ages is not None
                and len(self.children_ages) > self.children_count):
            raise ValueError("More child ages than children")
        return self


class TripContext(DomainModel):
    """Partial request: unlike TripRequest, unknowns need not be invented."""
    origin: str | None = None
    destination: str | None = None
    destination_country: str | None = None
    base_city: str | None = None
    places_of_interest: list[str] = Field(default_factory=list)
    itinerary_pace: str | None = None
    start_date: date | None = None
    travel_window: str | None = None
    duration_days: int | None = Field(default=None, ge=1, le=90)
    travellers: PartialTravellerGroup | None = None
    constraints: TripConstraints = Field(default_factory=TripConstraints)
    preferences: TripPreferences = Field(default_factory=TripPreferences)
    passport_nationalities: list[str] = Field(default_factory=list)
    residence_country: str | None = None
    residence_status: str | None = None
    accommodation_preferences: list[str] = Field(default_factory=list)
    mobility_preferences: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list, max_length=12)

    @field_validator("travellers", mode="before")
    @classmethod
    def accept_legacy_group(cls, value):
        if isinstance(value, TravellerGroup):
            return {**value.model_dump(), "children_count": value.children}
        return value


class Capability(StrEnum):
    DISCOVERY = "discovery"
    TRANSPORT = "transport"
    HOTEL = "hotel"
    VISA = "visa"
    ITINERARY = "itinerary"
    COMPLETE = "complete"


class Message(DomainModel):
    role: str
    text: str


class ContextField(StrEnum):
    ORIGIN = "origin"
    DESTINATION = "destination"
    DESTINATION_COUNTRY = "destination_country"
    BASE_CITY = "base_city"
    PLACES_OF_INTEREST = "places_of_interest"
    ITINERARY_PACE = "itinerary_pace"
    START_DATE = "start_date"
    TRAVEL_WINDOW = "travel_window"
    DURATION = "duration_days"
    ADULTS = "adults"
    CHILDREN_COUNT = "children_count"
    CHILDREN_AGES = "children_ages"
    MAX_FLIGHT_HOURS = "max_flight_hours"
    DIRECT_FLIGHTS_ONLY = "direct_flights_only"
    TOTAL_BUDGET = "total_budget"
    EXCLUDED_COUNTRIES = "excluded_countries"
    TRAVEL_STYLE = "travel_style"
    PRIORITY = "priority"
    ACTIVITIES = "preferred_activities"
    DIETARY = "dietary_preferences"
    PREFERRED_COUNTRIES = "preferred_countries"
    DIRECT_FLIGHTS_PREFERRED = "direct_flights_preferred"
    NATIONALITIES = "passport_nationalities"
    RESIDENCE_COUNTRY = "residence_country"
    RESIDENCE_STATUS = "residence_status"
    ACCOMMODATION = "accommodation_preferences"
    MOBILITY = "mobility_preferences"


# Gemini compiles structured output schemas into a constrained grammar.
# Nested bounded arrays and enum branches can exceed the provider's state limit.
# Schema overrides affect the JSON schema only, NOT Pydantic's enum validation.
RouterField = Annotated[ContextField, WithJsonSchema({"type": "string"})]
RouterCapability = Annotated[Capability, WithJsonSchema({"type": "string"})]


class ContextUpdate(DomainModel):
    field: RouterField
    # Provider schema intentionally has no nested array bounds.
    values: list[str] = Field(default_factory=list)
    quote: str
    clear: bool = False

    @field_validator("values")
    @classmethod
    def bound_values(cls, values):
        if len(values) > 20:
            raise ValueError("At most 20 values per update")
        return values

    @field_validator("quote")
    @classmethod
    def bound_quote(cls, value):
        if not 1 <= len(value) <= 500:
            raise ValueError("Quote must contain 1 to 500 characters")
        return value


class RouterDecision(DomainModel):
    """Provider-facing contract: simple JSON shape, strict client-side validation."""
    updates: list[ContextUpdate] = Field(default_factory=list)
    actions: list[RouterCapability] = Field(default_factory=list)
    intent_quote: str = ""
    resume_pending: bool = False
    candidate_limit: int = 3
    reply: str = ""
    follow_up_question: str = ""

    @field_validator("updates")
    @classmethod
    def bound_updates(cls, values):
        if len(values) > 24:
            raise ValueError("At most 24 context updates")
        return values

    @field_validator("actions")
    @classmethod
    def bound_actions(cls, values):
        if len(values) > 6:
            raise ValueError("At most 6 capabilities")
        return values

    @field_validator("candidate_limit")
    @classmethod
    def bound_candidates(cls, value):
        if not 1 <= value <= 5:
            raise ValueError("candidate_limit must be between 1 and 5")
        return value


class TurnDecision(DomainModel):
    """Internal, resolved decision. Kept compatible with v3 routing helpers."""
    context: TripContext
    actions: list[Capability] = Field(default_factory=list, max_length=6)
    candidate_limit: int = Field(default=3, ge=1, le=5)
    reply: str = ""
    follow_up_question: str | None = None


class PendingAction(DomainModel):
    action: Capability
    required_field: str
    question: str
    request: str
    candidate_limit: int = Field(default=3, ge=1, le=5)


class ConversationState(DomainModel):
    context: TripContext = Field(default_factory=TripContext)
    history: list[Message] = Field(default_factory=list)
    discoveries: list[DiscoveryOption] = Field(default_factory=list)
    reports: dict[str, Report] = Field(default_factory=dict)
    evidence: list[ResearchEvidence] = Field(default_factory=list)
    pending_actions: list[PendingAction] = Field(default_factory=list)


class RouterInput(TaskInput):
    context: TripContext
    recent_messages: list[Message]
    candidate_names: list[str]
    available_reports: list[str]
    message: str
    current_date: date
    pending_actions: list[PendingAction] = Field(default_factory=list)

    def to_crew_inputs(self) -> dict[str, str]:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        return {
            "latest_message": validated.message,
            "routing_context": validated.model_dump_json(exclude={"message"}, exclude_none=True, exclude_defaults=True),
        }


class SpecialistInput(TaskInput):
    context: TripContext
    message: str
    previous_findings: list[Finding] = Field(default_factory=list)
    pending_request: str | None = None
    candidate_limit: int = Field(default=3, ge=1, le=5)


class TurnResult(DomainModel):
    reply: str
    actions: list[Capability] = Field(default_factory=list)
    metrics: list[dict] = Field(default_factory=list)
    routing: dict = Field(default_factory=dict)