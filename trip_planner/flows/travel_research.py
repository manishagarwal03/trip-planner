from __future__ import annotations

from time import perf_counter
from typing import TypeVar

from crewai import Agent, Crew
from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field

from trip_planner.crews.travel_research import (
    create_destination_discovery_crew,
    create_primary_transportation_crew,
    create_local_transportation_crew,
)
from trip_planner.models.discovery import DestinationDiscoveryResult
from trip_planner.models.transportation import (
    EvaluatedDestination,
    LocalTransportationResult,
    PrimaryTransportationResult,
)
from trip_planner.models.travel_research import (
    DestinationResearchContext,
    TravelResearchResult,
)
from trip_planner.models.task_input import TaskInput
from trip_planner.models.travel_inputs import (
    DestinationDiscoveryInput,
    LocalPrimaryTransportationContext,
    LocalTransportationCandidate,
    LocalTransportationInput,
    LocalTransportationOption,
    PrimaryTransportationInput,
    ResearchNotes,
)
from trip_planner.models.trip import TripRequest
from trip_planner.services.candidate_validation import validate_candidates
from trip_planner.services.transportation_validation import (
    destination_key,
    validate_transportation,
)

OutputT = TypeVar("OutputT", bound=BaseModel)

class TravelResearchState(BaseModel):
    """Business data shared across the travel research workflow."""

    request: TripRequest | None = None
    result: TravelResearchResult | None = None
    metrics: list[dict] = Field(default_factory=list)
    completed_stages: list[str] = Field(default_factory=list)


def merge_unique(*collections: list[str]) -> list[str]:
    return list(dict.fromkeys(
        value for collection in collections for value in collection
    ))


def validate_local_assessments(
    result: LocalTransportationResult,
    shortlisted_destinations: list[EvaluatedDestination],
) -> tuple[LocalTransportationResult, list[str]]:
    """Reject unexpected and duplicate local assessments; report omissions."""
    expected = {
        destination_key(item.assessment.city_or_region, item.assessment.country)
        for item in shortlisted_destinations
    }
    seen = set()
    accepted = []
    warnings = []

    for assessment in result.assessments:
        key = destination_key(assessment.city_or_region, assessment.country)
        if key not in expected:
            warnings.append(
                f"Unexpected local transportation assessment ignored: "
                f"{assessment.city_or_region}, {assessment.country}"
            )
            continue
        if key in seen:
            warnings.append(
                f"Duplicate local transportation assessment ignored: "
                f"{assessment.city_or_region}, {assessment.country}"
            )
            continue
        seen.add(key)
        accepted.append(assessment)

    for city, country in sorted(expected - seen):
        warnings.append(
            f"Missing local transportation assessment: {city}, {country}"
        )

    return result.model_copy(update={"assessments": accepted}), warnings


def _research_notes(
    *results: DestinationDiscoveryResult | PrimaryTransportationResult,
) -> ResearchNotes:
    """Project only supporting notes; merge duplicates across source stages."""
    return ResearchNotes(
        assumptions=merge_unique(*(result.assumptions for result in results)),
        limitations=merge_unique(*(result.limitations for result in results)),
        unresolved_requirements=merge_unique(
            *(result.unresolved_requirements for result in results)
        ),
    )


def _local_candidate(
    context: DestinationResearchContext,
    evaluated: EvaluatedDestination,
) -> LocalTransportationCandidate:
    """Adapt the workflow's data to the local task's smaller contract."""
    return LocalTransportationCandidate(
        candidate=context.candidate,
        primary_transportation=LocalPrimaryTransportationContext(
            evaluated_options=[
                LocalTransportationOption(
                    option=item.option,
                    constraints=item.constraints,
                )
                for item in evaluated.evaluated_options
            ],
            onward_transfer_summary=evaluated.assessment.onward_transfer_summary,
            estimated_onward_transfer_hours=evaluated.assessment.estimated_onward_transfer_hours,
            considerations=evaluated.assessment.considerations,
        ),
    )


class TravelResearchFlow(Flow[TravelResearchState]):
    """
    Run discovery, primary transportation and local transportation
    using a shared Travel Agent and deterministically validated context.

    Construct a fresh Flow and agent for every trip. Crews are created
    immediately before use, not upfront or in parallel.
    """

    def __init__(
        self,
        agent: Agent,
        max_candidates: int = 10,
        shortlist_size: int = 3,
        max_options_per_destination: int = 2,
        verbose: bool = False,
    ):
        if min(max_candidates, shortlist_size, max_options_per_destination) < 1:
            raise ValueError("Candidate, shortlist and option limits must be positive")

        super().__init__()
        self._agent = agent
        self._max_candidates = max_candidates
        self._shortlist_size = shortlist_size
        self._max_options_per_destination = max_options_per_destination
        self._verbose = verbose

    @property
    def request(self) -> TripRequest:
        if self.state.request is None:
            raise RuntimeError("Trip request is not initialized")
        return self.state.request

    @property
    def research(self) -> TravelResearchResult:
        if self.state.result is None:
            raise RuntimeError("Travel research is not initialized")
        return self.state.result

    def _execute_crew(
        self,
        name: str,
        crew: Crew,
        task_input: TaskInput,
        output_model: type[OutputT],
    ) -> OutputT:
        usage_before = self._agent.llm.get_token_usage_summary()
        started = perf_counter()
        result = crew.kickoff(inputs=task_input.to_crew_inputs())
        usage_after = self._agent.llm.get_token_usage_summary()
        elapsed = round(perf_counter() - started, 3)

        if not isinstance(result.pydantic, output_model):
            raise RuntimeError(
                f"{name} did not return {output_model.__name__}"
            )

        usage = result.token_usage
        if usage is None:
            reported_usage = {}
        elif hasattr(usage, "model_dump"):
            reported_usage = usage.model_dump(mode="json")
        else:
            reported_usage = {"raw": str(usage)}

        # CrewAI 1.15.54 exposes cumulative per-LLM token counters.
        # Use the delta so shared-agent calls are not counted twice.
        token_usage = usage_after.delta_since(usage_before).model_dump(
            mode="json"
        )
        self.state.metrics.append({
            "stage": name,
            "elapsed_seconds": elapsed,
            "token_usage": token_usage,
            "reported_token_usage": reported_usage,
        })
        self.state.completed_stages.append(name)

        print(f"{name}: {elapsed:.3f}s, stage usage: {token_usage}")
        if self._verbose:
            print(result.pydantic.model_dump_json(indent=2))

        return result.pydantic

    @start()
    def discover_destinations(self) -> None:
        if self.state.result is not None:
            raise RuntimeError("Use a fresh TravelResearchFlow for each trip")

        request = self.request

        print("\nSTAGE 1: DESTINATION DISCOVERY")
        crew = create_destination_discovery_crew(
            agent=self._agent,
            max_candidates=self._max_candidates,
            verbose=self._verbose,
        )
        discovery = self._execute_crew(
            name="destination_discovery",
            crew=crew,
            task_input=DestinationDiscoveryInput(trip_request=request),
            output_model=DestinationDiscoveryResult,
        )

        # Apply deterministic rules before another LLM sees the candidates.
        validation = validate_candidates(
            request=request,
            discovery=discovery,
            max_candidates=self._max_candidates,
        )
        self.state.result = TravelResearchResult(
            request=request,
            discovery=discovery,
            candidate_validation=validation,
            destinations=[
                DestinationResearchContext(candidate=candidate)
                for candidate in validation.accepted_candidates
            ],
            unresolved_requirements=merge_unique(
                request.unresolved_requirements,
                discovery.unresolved_requirements,
            ),
        )
        self.state.completed_stages.append("candidate_validation")

        print(f"Generated candidates: {validation.total_candidates}")
        print(f"Accepted candidates: {validation.accepted_count}")
        if not self.research.destinations:
            self.research.warnings.append(
                "No eligible destination candidates. "
                "Transportation research was skipped."
            )

    @listen(discover_destinations)
    def research_primary_transportation(self) -> None:
        research = self.research
        if not research.destinations:
            return

        print("\nSTAGE 2: PRIMARY TRANSPORTATION")
        candidates = [context.candidate for context in research.destinations]
        task_input = PrimaryTransportationInput(
            trip_request=self.request,
            candidates=candidates,
            research_notes=_research_notes(research.discovery),
        )

        crew = create_primary_transportation_crew(
            agent=self._agent,
            max_options_per_destination=self._max_options_per_destination,
            verbose=self._verbose,
        )

        primary = self._execute_crew(
            name="primary_transportation",
            crew=crew,
            task_input=task_input,
            output_model=PrimaryTransportationResult,
        )
        research.primary_transportation = primary
        research.unresolved_requirements = merge_unique(
            research.unresolved_requirements, primary.unresolved_requirements
        )

        validation = validate_transportation(
            request=self.request,
            candidates=candidates,
            transportation=primary,
            shortlist_size=self._shortlist_size,
        )
        research.transportation_validation = validation
        research.warnings.extend(validation.warnings)

        evaluated_by_key = {
            destination_key(item.assessment.city_or_region, item.assessment.country): item
            for item in validation.evaluated_destinations
        }
        shortlisted_keys = {
            destination_key(item.assessment.city_or_region, item.assessment.country)
            for item in validation.shortlisted_destinations
        }

        for context in research.destinations:
            key = destination_key(
                context.candidate.city_or_region, context.candidate.country
            )
            context.primary_transportation = evaluated_by_key.get(key)
            context.shortlisted = key in shortlisted_keys

        self.state.completed_stages.append("transportation_validation")
        print(f"Shortlisted destinations: {len(shortlisted_keys)}")
        if not shortlisted_keys:
            research.warnings.append(
                "No promising transportation options were identified. "
                "Local transportation research was skipped."
            )

    @listen(research_primary_transportation)
    def research_local_transportation(self) -> None:
        research = self.research
        validation = research.transportation_validation

        if validation is None or not validation.shortlisted_destinations:
            return

        print("\nSTAGE 3: LOCAL TRANSPORTATION")
        contexts_by_key = {
            destination_key(
                context.candidate.city_or_region, context.candidate.country
            ): context
            for context in research.destinations
        }
        # Preserve the deterministic shortlist order.
        if research.primary_transportation is None:
            raise RuntimeError("Primary transportation result is missing")
        task_input = LocalTransportationInput(
            trip_request=self.request,
            destinations=[
                _local_candidate(
                    contexts_by_key[destination_key(
                        evaluated.assessment.city_or_region,
                        evaluated.assessment.country,
                    )],
                    evaluated,
                )
                for evaluated in validation.shortlisted_destinations
            ],
            research_notes=_research_notes(
                research.discovery, research.primary_transportation
            ),
        )

        crew = create_local_transportation_crew(
            agent=self._agent,
            verbose=self._verbose,
        )
        local = self._execute_crew(
            name="local_transportation",
            crew=crew,
            task_input=task_input,
            output_model=LocalTransportationResult,
        )

        local, warnings = validate_local_assessments(
            result=local,
            shortlisted_destinations=validation.shortlisted_destinations,
        )
        research.local_transportation = local
        research.warnings.extend(warnings)
        research.unresolved_requirements = merge_unique(
            research.unresolved_requirements, local.unresolved_requirements
        )

        for assessment in local.assessments:
            key = destination_key(assessment.city_or_region, assessment.country)
            contexts_by_key[key].local_transportation = assessment

        self.state.completed_stages.append("local_transportation_validation")

    @listen(research_local_transportation)
    def finalize(self) -> TravelResearchResult:
        self.research.warnings = merge_unique(self.research.warnings)
        self.state.completed_stages.append("finalization")
        return self.research