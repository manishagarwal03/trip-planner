"""In-memory conversational state. No database or shared cache required."""
from datetime import date
import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, WithJsonSchema, field_validator, model_validator
from trip_planner.models.common import DomainModel
from trip_planner.models.presentation import AdvisorPresentation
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
    origin_country: str | None = None
    travel_scope: Literal["domestic", "international"] | None = None
    max_drive_hours: float | None = Field(default=None, gt=0)
    party_size: int | None = Field(default=None, ge=1)
    destination: str | None = None
    destination_country: str | None = None
    base_city: str | None = None
    places_of_interest: list[str] = Field(default_factory=list)
    itinerary_pace: str | None = None
    start_date: date | None = None
    return_date: date | None = None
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

    @model_validator(mode="after")
    def valid_date_order(self):
        if self.start_date and self.return_date and self.return_date < self.start_date:
            raise ValueError("Return date precedes departure date")
        return self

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


class ExecutionType(StrEnum):
    DIRECT_REPLY = "direct_reply"
    CLARIFICATION = "clarification"
    TOOL = "tool"
    SPECIALIST = "specialist"


class ResponseMode(StrEnum):
    DIRECT_RENDER = "direct_render"
    LLM_SYNTHESIS = "llm_synthesis"


class Message(DomainModel):
    role: str
    text: str


class ContextField(StrEnum):
    ORIGIN = "origin"
    ORIGIN_COUNTRY = "origin_country"
    TRAVEL_SCOPE = "travel_scope"
    MAX_DRIVE_HOURS = "max_drive_hours"
    PARTY_SIZE = "party_size"
    DESTINATION = "destination"
    DESTINATION_COUNTRY = "destination_country"
    BASE_CITY = "base_city"
    PLACES_OF_INTEREST = "places_of_interest"
    ITINERARY_PACE = "itinerary_pace"
    START_DATE = "start_date"
    RETURN_DATE = "return_date"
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
    NOTES = "notes"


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


class IntentFields(DomainModel):
    """Shared routing fields; new Concierge schema does not contain context updates."""
    actions: list[RouterCapability] = Field(default_factory=list)
    intent_quote: str = ""
    resume_pending: bool = False
    candidate_limit: int = 3
    compare_previous_candidates: bool = False
    # A display request over retained research, not permission for a fresh lookup.
    retained_view: str = ""
    selected_candidate: str = ""
    research_scope: str = ""
    reply: str = ""
    follow_up_question: str = ""
    # Flat scalar fields avoid the nested constrained grammar that previously
    # failed with Gemini. JSON arguments are parsed and typed locally.
    execution_type: str = ""
    tool_name: str = ""
    tool_arguments: str = ""
    response_mode: str = ""

    @field_validator("retained_view")
    @classmethod
    def valid_retained_view(cls, value):
        if value not in {"", "recommend_one", "compare", "recap", "hotel_pick", "hotel_activities", "budget_recap"}:
            raise ValueError("Unknown retained answer view")
        return value

    @field_validator("execution_type")
    @classmethod
    def valid_execution(cls, value):
        if value:
            ExecutionType(value)
        return value

    @field_validator("response_mode")
    @classmethod
    def valid_response_mode(cls, value):
        if value:
            ResponseMode(value)
        return value

    @field_validator("tool_arguments")
    @classmethod
    def bound_tool_arguments(cls, value):
        if len(value) > 3000:
            raise ValueError("Tool arguments are too long")
        return value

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


class RouterDecision(IntentFields):
    """Legacy combined output / internal compatibility adapter, not a live LLM schema."""
    updates: list[ContextUpdate] = Field(default_factory=list)

    @field_validator("updates")
    @classmethod
    def bound_updates(cls, values):
        if len(values) > 24:
            raise ValueError("At most 24 context updates")
        return values



class IntentDecision(IntentFields):
    """Concierge output; no context fields or state mutations."""
    execution_type: str
    context_extraction_required: bool
    context_extraction_optional: bool = False
    replace_trip_location: bool = False

    @model_validator(mode="after")
    def consistent_execution(self):
        mode = ExecutionType(self.execution_type)
        if self.context_extraction_optional and (
                not self.context_extraction_required or self.replace_trip_location or self.resume_pending
                or mode != ExecutionType.SPECIALIST
                or len(self.actions) != 1
                or self.actions[0] not in {Capability.HOTEL, Capability.TRANSPORT}):
            raise ValueError("Optional extraction is only for nonessential hotel or transport preferences")
        if self.replace_trip_location and not self.context_extraction_required:
            raise ValueError("Trip location replacement requires context extraction")
        if (self.actions or self.context_extraction_required) and not self.intent_quote:
            raise ValueError("Research or context extraction requires a current user quote")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("Actions must be unique")
        if self.resume_pending and (mode != ExecutionType.SPECIALIST or not self.context_extraction_required):
            raise ValueError("Resume requires specialist and context extraction")
        if mode == ExecutionType.SPECIALIST:
            if not self.actions:
                raise ValueError("Specialist execution requires at least one capability")
        elif mode == ExecutionType.TOOL:
            expected = {"route": {"transport"}, "flights": {"transport"},
                        "matrix": {"itinerary"}, "places": {"hotel", "itinerary"}}
            if (len(self.actions) != 1 or
                    self.actions[0].value not in expected.get(self.tool_name, set())):
                raise ValueError("Tool requires a matching capability")
            if self.response_mode != "direct_render":
                raise ValueError("Direct tools require direct_render")
            try:
                params = json.loads(self.tool_arguments)
            except (TypeError, ValueError):
                raise ValueError("Tool arguments must be a JSON object") from None
            if not isinstance(params, dict):
                raise ValueError("Tool arguments must be a JSON object")
        else:
            if self.actions:
                raise ValueError("Reply or clarification cannot select actions")
            if mode == ExecutionType.CLARIFICATION and not self.follow_up_question:
                raise ValueError("Clarification requires a question")
            if mode == ExecutionType.DIRECT_REPLY and not self.reply and not self.context_extraction_required:
                raise ValueError("Direct reply requires a reply")
        if mode != ExecutionType.TOOL and (self.tool_name or self.tool_arguments or self.response_mode):
            raise ValueError("Only tool execution may specify a direct tool")
        return self


class ContextExtraction(DomainModel):
    """Only grounded context patches; cannot route or answer the user."""
    updates: list[ContextUpdate] = Field(default_factory=list)

    @field_validator("updates")
    @classmethod
    def bound_updates(cls, values):
        if len(values) > 24:
            raise ValueError("At most 24 context updates")
        return values



class IntentWireFields(DomainModel):
    """Shared flat routing fields; provider objects are proposals only."""
    actions: list[Capability] = Field(default_factory=list)
    intent_quote: str = ""
    resume_pending: bool = False
    candidate_limit: int = 3
    compare_previous_candidates: bool = False
    # A display request over retained research, not permission for a fresh lookup.
    retained_view: str = ""
    selected_candidate: str = ""
    research_scope: str = ""
    reply: str = ""
    follow_up_question: str = ""
    execution_type: ExecutionType
    tool_name: str = ""
    tool_arguments: str = ""
    response_mode: str = ""
    replace_trip_location: bool = False


class IntentProposal(IntentWireFields):
    """Legacy split provider schema (retained for compatibility)."""
    context_extraction_required: bool
    context_extraction_optional: bool = False


class ContextUpdateProposal(DomainModel):
    """Loose wire row; a bad quote or field must not invalidate other rows."""
    field: str = ""
    values: list[str] = Field(default_factory=list)
    quote: str = ""
    clear: bool = False


class ContextExtractionProposal(DomainModel):
    updates: list[ContextUpdateProposal] = Field(default_factory=list)


class ConversationProposal(IntentWireFields):
    """One provider output for understanding the latest user turn."""
    material_context_change: bool = False
    updates: list[ContextUpdateProposal] = Field(default_factory=list)


class CombinedTurnDecision(IntentDecision):
    """Locally validated intent plus independently validated context rows."""
    material_context_change: bool = False
    updates: list[ContextUpdate] = Field(default_factory=list)

    @field_validator("updates")
    @classmethod
    def bound_context_rows(cls, values):
        if len(values) > 24:
            raise ValueError("At most 24 context updates")
        return values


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
    research_scope: str = ""
    context_repair: bool = False


class ConversationState(DomainModel):
    context: TripContext = Field(default_factory=TripContext)
    history: list[Message] = Field(default_factory=list)
    discoveries: list[DiscoveryOption] = Field(default_factory=list)
    # One-turn reference, only from a validated retained recommendation.
    last_recommended_candidate: str | None = None
    # Turn-local reference focus; not a confirmed hotel selection.
    recent_research_subject: str | None = None
    recent_hotel_candidate: str | None = None
    activity_reference_pending: bool = False
    reports: dict[str, Report] = Field(default_factory=dict)
    evidence: list[ResearchEvidence] = Field(default_factory=list)
    origin_country_evidence_ids: list[str] = Field(default_factory=list)
    pending_actions: list[PendingAction] = Field(default_factory=list)


class RouterInput(TaskInput):
    context: TripContext
    recent_messages: list[Message]
    candidate_names: list[str]
    available_reports: list[str]
    retained_hotel_names: list[str] = Field(default_factory=list)
    retained_hotel_summaries: list[dict] = Field(default_factory=list)
    retained_budget_complete: bool = False
    recent_research_subject: str | None = None
    recent_hotel_candidate: str | None = None
    activity_reference_pending: bool = False
    candidate_summaries: list[dict] = Field(default_factory=list)
    last_recommended_candidate: str | None = None
    message: str
    current_date: date
    pending_actions: list[PendingAction] = Field(default_factory=list)
    available_live_tools: list[str] = Field(default_factory=list)
    retry_hint: str = ""

    def to_crew_inputs(self) -> dict[str, str]:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        reference = validated.model_dump(mode="json", exclude={"message", "context"},
                                         exclude_none=True, exclude_defaults=True)
        # Drop empty reference collections; keep explicit availability/pending
        # state so absence cannot imply a tool or an unfinished request.
        for key in ("candidate_names", "candidate_summaries", "available_reports", "recent_messages"):
            if not reference.get(key):
                reference.pop(key, None)
        # The confirmed state already captures a successful setup acknowledgement.
        # Keep all user turns and any meaningful assistant reply/question.
        if "recent_messages" in reference:
            reference["recent_messages"] = [m for m in reference["recent_messages"]
                if not (m["role"] == "assistant" and m["text"] in {
                    "I've updated the confirmed trip details.",
                    "Those trip details are already recorded.",
                    "No new trip details were confirmed.",
                })]
        reference.setdefault("pending_actions", [])
        reference.setdefault("available_live_tools", [])
        return {
            "latest_message": validated.message,
            "confirmed_context": validated.context.model_dump_json(exclude_none=True, exclude_defaults=True),
            "routing_context": json.dumps(reference, ensure_ascii=False, separators=(",", ":")),
        }


class ContextExtractionInput(TaskInput):
    context: TripContext
    message: str
    current_date: date
    candidate_names: list[str] = Field(default_factory=list)
    pending_fields: list[str] = Field(default_factory=list)
    capabilities: list[Capability] = Field(default_factory=list)
    replace_trip_location: bool = False
    retry_hint: str = ""


    def to_crew_inputs(self) -> dict[str, str]:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        return {
            "latest_message": validated.message,
            "confirmed_context": validated.context.model_dump_json(exclude_none=True, exclude_defaults=True),
            "extraction_scope": validated.model_dump_json(
                exclude={"message", "context"}, exclude_none=True, exclude_defaults=True),
        }


class SpecialistInput(TaskInput):
    context: TripContext
    message: str
    previous_findings: list[Finding] = Field(default_factory=list)
    prior_candidates: list[str] = Field(default_factory=list)
    research_scope: str = ""
    retained_hotel_names: list[str] = Field(default_factory=list)
    compare_previous_candidates: bool = False
    pending_request: str | None = None
    candidate_limit: int = Field(default=3, ge=1, le=5)
    research_retry_hint: str = ""
    research_draft: str = ""
    # Transient provider data for this execution only, never conversation state.
    prefetched_research: str = ""
    # Prompt projection only; full confirmed state remains in Flow and tools.
    capability: Capability | None = None

    def to_crew_inputs(self) -> dict[str, str]:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        payload = validated.model_dump(mode="json", exclude={"capability"},
                                       exclude_none=True, exclude_defaults=True)
        # Do not discard non-default facts across research domains, except
        # accommodation/itinerary style preferences unrelated to entry rules.
        # Keep route, party, dates, documents, constraints and latest message.
        if validated.capability == Capability.VISA:
            context = payload.get("context", {})
            for key in ("accommodation_preferences", "itinerary_pace"):
                context.pop(key, None)
        # Preserve the explicit candidate count; omission must not change
        # task semantics when the default is requested.
        payload["candidate_limit"] = validated.candidate_limit
        return {"task_input": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}


class TurnResult(DomainModel):
    reply: str
    presentation: AdvisorPresentation | None = None
    sources: list[dict[str, str]] = Field(default_factory=list)
    actions: list[Capability] = Field(default_factory=list)
    metrics: list[dict] = Field(default_factory=list)
    routing: dict = Field(default_factory=dict)