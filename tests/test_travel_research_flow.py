import json
from unittest.mock import patch

import pytest
from crewai import Agent, LLM

from scripts.run_travel_research import run_travel_research
from trip_planner.crews.travel_research import (
    create_destination_discovery_crew,
    create_local_transportation_crew,
    create_primary_transportation_crew,
)
from trip_planner.flows.travel_research import TravelResearchFlow
from trip_planner.llm import LLMOverrides
from trip_planner.models.discovery import (
    DestinationCandidate,
    DestinationDiscoveryResult,
)
from trip_planner.models.transportation import (
    ConvenienceLevel,
    LocalTransportationAssessment,
    LocalTransportationResult,
    PrimaryTransportationAssessment,
    PrimaryTransportationResult,
    TransportationMode,
    TransportationOption,
)
from trip_planner.models.travel_inputs import (
    DestinationDiscoveryInput,
    LocalPrimaryTransportationContext,
    LocalTransportationCandidate,
    LocalTransportationInput,
    LocalTransportationOption,
    PrimaryTransportationInput,
)
from trip_planner.models.travel_research import TravelResearchResult
from trip_planner.models.trip import (
    TravellerGroup,
    TripConstraints,
    TripRequest,
)


@pytest.fixture
def agent():
    return Agent(
        role="Travel Researcher",
        goal="Research travel options",
        backstory="Test travel specialist",
        llm=LLM(model="openai/gpt-4o-mini", api_key="test-api-key"),
        verbose=False,
        allow_delegation=False,
    )


@pytest.fixture
def request_data():
    return TripRequest(
        origin="Dubai",
        duration_days=5,
        travellers=TravellerGroup(adults=2, children_ages=[9]),
        constraints=TripConstraints(
            max_flight_hours=4,
            direct_flights_only=True,
            excluded_countries=["Oman"],
        ),
        unresolved_requirements=["dates"],
    )


def candidate(city, country):
    return DestinationCandidate(
        city_or_region=city,
        country=country,
        suitability_rationale=f"Reason for {city}",
        relevant_experiences=[f"Attractions in {city}"],
        feasibility_questions=[f"Connectivity to {city}"],
    )


def primary_assessment(city, country, flight_hours):
    return PrimaryTransportationAssessment(
        city_or_region=city,
        country=country,
        options=[TransportationOption(
            mode=TransportationMode.FLIGHT,
            departure_hub="Dubai",
            arrival_hub=city,
            description="Provisional flight",
            estimated_max_flight_segment_hours=flight_hours,
            nonstop=True,
            convenience=ConvenienceLevel.HIGH,
        )],
    )


def local_assessment(city, country):
    return LocalTransportationAssessment(
        city_or_region=city,
        country=country,
        recommended_mobility_strategy="Provisional private transfer",
    )


def stub_execution(monkeypatch, agent, responses):
    """Run real Crew/Task/Flow orchestration without calling an LLM."""
    calls = []

    def execute_task(self, task, context=None, tools=None):
        assert self is agent
        assert self.agent_executor.crew is self.crew
        calls.append((task.name, task.description))
        return responses[task.name].model_dump_json()

    monkeypatch.setattr(Agent, "execute_task", execute_task)
    return calls


def run_flow(agent, request_data, **kwargs):
    flow = TravelResearchFlow(agent=agent, **kwargs)
    flow.state.request = request_data
    flow.kickoff()
    assert flow.state.result is not None
    assert flow.state.completed_stages[-1] == "finalization"
    return flow


def test_shared_agent_factories(agent):
    # Construct sequentially just as the Flow does.
    for factory in (
        create_destination_discovery_crew,
        create_primary_transportation_crew,
        create_local_transportation_crew,
    ):
        with patch(
            "trip_planner.crews.travel_research.create_travel_agent"
        ) as create_agent:
            crew = factory(agent=agent, verbose=False)
            assert crew.agents[0] is agent
            assert crew.tasks[0].agent is agent
            assert len(crew.tasks) == 1
            assert "{task_input}" in crew.tasks[0].description
            assert "{trip_request}" not in crew.tasks[0].description
            assert crew.planning is False
            assert crew.memory is False
            assert crew.cache is False
            create_agent.assert_not_called()


def test_flow_validates_and_propagates_context(
    agent, request_data, monkeypatch
):
    responses = {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[
                candidate("Muscat", "Oman"),
                candidate("Tbilisi", "Georgia"),
                candidate("Distant City", "Example Country"),
            ],
            assumptions=["discovery assumption"],
            limitations=["discovery limitation"],
            unresolved_requirements=["dates", "nationality"],
        ),
        "primary_transportation": PrimaryTransportationResult(
            assessments=[
                primary_assessment("Tbilisi", "Georgia", 3),
                primary_assessment("Distant City", "Example Country", 8),
                primary_assessment("Unexpected", "Example Country", 3),
            ],
            assumptions=["primary assumption"],
            limitations=["primary limitation"],
            unresolved_requirements=["flight times"],
        ),
        "local_transportation": LocalTransportationResult(
            assessments=[
                local_assessment("Tbilisi", "Georgia"),
                local_assessment("Tbilisi", "Georgia"),
                local_assessment("Muscat", "Oman"),
            ],
            unresolved_requirements=["nationality", "driver permit"],
        ),
    }
    calls = stub_execution(monkeypatch, agent, responses)
    flow = run_flow(agent, request_data, shortlist_size=1)
    result = flow.state.result

    assert [name for name, _ in calls] == [
        "destination_discovery", "primary_transportation", "local_transportation"
    ]
    assert len(flow.state.metrics) == 3
    assert result.candidate_validation.accepted_count == 2
    assert result.candidate_validation.rejected_count == 1
    assert len(result.destinations) == 2

    def extract_input(prompt):
        data = prompt.split("INPUT DATA:\n\n", 1)[1]
        return data.split("\n\nOBJECTIVE:", 1)[0]

    discovery_input = DestinationDiscoveryInput.model_validate_json(
        extract_input(calls[0][1])
    )
    assert discovery_input.trip_request == request_data

    primary_prompt, local_prompt = calls[1][1], calls[2][1]
    primary_input = PrimaryTransportationInput.model_validate_json(
        extract_input(primary_prompt)
    )
    assert [c.city_or_region for c in primary_input.candidates] == [
        "Tbilisi", "Distant City"
    ]
    assert primary_input.research_notes.assumptions == ["discovery assumption"]

    local_data = json.loads(extract_input(local_prompt))
    local_input = LocalTransportationInput.model_validate(local_data)
    assert len(local_input.destinations) == 1
    assert local_input.destinations[0].candidate.city_or_region == "Tbilisi"
    assert local_input.research_notes.assumptions == [
        "discovery assumption", "primary assumption"
    ]
    assert local_input.research_notes.unresolved_requirements == [
        "dates", "nationality", "flight times"
    ]
    # No Flow-only state or duplicate options in the local task contract.
    local_candidate = local_data["destinations"][0]
    assert set(local_candidate) == {"candidate", "primary_transportation"}
    context = local_candidate["primary_transportation"]
    assert set(context) == {
        "evaluated_options", "onward_transfer_summary",
        "estimated_onward_transfer_hours", "considerations",
    }
    assert set(context["evaluated_options"][0]) == {"option", "constraints"}
    assert context["evaluated_options"][0]["constraints"]
    assert "Reason for Tbilisi" in primary_prompt
    assert "Attractions in Tbilisi" in primary_prompt
    assert "Connectivity to Tbilisi" in primary_prompt
    assert "discovery assumption" in primary_prompt
    assert "discovery limitation" in primary_prompt
    assert "Muscat" not in primary_prompt

    assert "Reason for Tbilisi" in local_prompt
    assert "Attractions in Tbilisi" in local_prompt
    assert "Connectivity to Tbilisi" in local_prompt
    assert "discovery assumption" in local_prompt
    assert "primary assumption" in local_prompt
    assert "primary limitation" in local_prompt
    assert "evaluated_options" in local_prompt
    assert "Distant City" not in local_prompt
    assert "Muscat" not in local_prompt
    assert "Unexpected" not in local_prompt

    selected, rejected = result.destinations
    assert selected.shortlisted is True
    assert selected.primary_transportation is not None
    assert selected.local_transportation is not None
    assert rejected.shortlisted is False
    assert rejected.local_transportation is None
    assert len(result.local_transportation.assessments) == 1
    assert any("Duplicate local" in warning for warning in result.warnings)
    assert any("Unexpected local" in warning for warning in result.warnings)
    assert result.unresolved_requirements == [
        "dates", "nationality", "flight times", "driver permit"
    ]
    assert TravelResearchResult.model_validate_json(
        result.model_dump_json()
    ) == result


def test_no_eligible_candidates_skips_both_transportation_stages(
    agent, request_data, monkeypatch
):
    calls = stub_execution(monkeypatch, agent, {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[candidate("Muscat", "Oman")],
        ),
    })
    flow = run_flow(agent, request_data)
    assert [name for name, _ in calls] == ["destination_discovery"]
    assert flow.state.result.destinations == []
    assert flow.state.result.primary_transportation is None
    assert flow.state.result.local_transportation is None
    assert any("No eligible" in w for w in flow.state.result.warnings)


def test_empty_shortlist_skips_local_research(agent, request_data, monkeypatch):
    calls = stub_execution(monkeypatch, agent, {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[candidate("Far City", "Example Country")],
        ),
        "primary_transportation": PrimaryTransportationResult(
            assessments=[primary_assessment("Far City", "Example Country", 9)],
        ),
    })
    flow = run_flow(agent, request_data)
    assert [name for name, _ in calls] == [
        "destination_discovery", "primary_transportation"
    ]
    assert flow.state.result.transportation_validation.shortlisted_destinations == []
    assert flow.state.result.local_transportation is None
    assert any("Local transportation research was skipped" in w
               for w in flow.state.result.warnings)


def test_missing_local_assessment_is_reported(agent, request_data, monkeypatch):
    stub_execution(monkeypatch, agent, {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[candidate("Tbilisi", "Georgia")],
        ),
        "primary_transportation": PrimaryTransportationResult(
            assessments=[primary_assessment("Tbilisi", "Georgia", 3)],
        ),
        "local_transportation": LocalTransportationResult(),
    })
    flow = run_flow(agent, request_data)
    assert flow.state.result.destinations[0].local_transportation is None
    assert any("Missing local" in w for w in flow.state.result.warnings)


def test_runner_creates_only_one_agent(agent, request_data, monkeypatch):
    calls = stub_execution(monkeypatch, agent, {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[candidate("Tbilisi", "Georgia")],
        ),
        "primary_transportation": PrimaryTransportationResult(
            assessments=[primary_assessment("Tbilisi", "Georgia", 3)],
        ),
        "local_transportation": LocalTransportationResult(
            assessments=[local_assessment("Tbilisi", "Georgia")],
        ),
    })
    with patch(
        "scripts.run_travel_research.create_travel_agent", return_value=agent
    ) as factory:
        result, metrics = run_travel_research(
            request=request_data, overrides=LLMOverrides()
        )
    factory.assert_called_once()
    assert len(calls) == len(metrics) == 3
    assert result.destinations[0].local_transportation is not None


@pytest.mark.parametrize("field", [
    "max_candidates", "shortlist_size", "max_options_per_destination"
])
def test_invalid_limits(agent, field):
    with pytest.raises(ValueError, match="must be positive"):
        TravelResearchFlow(agent=agent, **{field: 0})



def test_real_agent_executor_with_mock_provider(agent, request_data, monkeypatch):
    """Mock only the provider, so the actual agent execution is exercised."""
    responses = {
        "destination_discovery": DestinationDiscoveryResult(
            candidates=[candidate("Tbilisi", "Georgia")],
        ),
        "primary_transportation": PrimaryTransportationResult(
            assessments=[primary_assessment("Tbilisi", "Georgia", 3)],
        ),
        "local_transportation": LocalTransportationResult(
            assessments=[local_assessment("Tbilisi", "Georgia")],
        ),
    }
    calls = []

    def call(self, messages, *args, **kwargs):
        task = kwargs["from_task"]
        assert kwargs["from_agent"] is agent
        assert agent.agent_executor.crew is agent.crew
        calls.append(task.name)
        # Emulate cumulative provider token reporting.
        self._token_usage["prompt_tokens"] += 100
        self._token_usage["completion_tokens"] += 50
        self._token_usage["total_tokens"] += 150
        self._token_usage["successful_requests"] += 1
        return responses[task.name].model_dump_json()

    monkeypatch.setattr(type(agent.llm), "call", call)
    flow = run_flow(agent, request_data)
    assert calls == [
        "destination_discovery", "primary_transportation", "local_transportation"
    ]
    assert [m["token_usage"]["total_tokens"] for m in flow.state.metrics] == [
        150, 150, 150,
    ]
    assert [m["token_usage"]["successful_requests"] for m in flow.state.metrics] == [
        1, 1, 1,
    ]
    assert flow.state.result.destinations[0].local_transportation is not None



def test_transportation_tasks_can_run_standalone(agent, request_data, monkeypatch):
    """Typed contracts can be assembled without any previous task or Flow."""
    destination = candidate("Tbilisi", "Georgia")
    primary = primary_assessment("Tbilisi", "Georgia", 3)
    responses = {
        "primary_transportation": PrimaryTransportationResult(assessments=[primary]),
        "local_transportation": LocalTransportationResult(
            assessments=[local_assessment("Tbilisi", "Georgia")]
        ),
    }
    calls = stub_execution(monkeypatch, agent, responses)

    primary_inputs = PrimaryTransportationInput(
        trip_request=request_data,
        candidates=[destination],
    )
    primary_crew = create_primary_transportation_crew(agent=agent, verbose=False)
    primary_result = primary_crew.kickoff(inputs=primary_inputs.to_crew_inputs())
    assert primary_result.pydantic == responses["primary_transportation"]

    # Input could equally be populated from an API or database.
    local_inputs = LocalTransportationInput(
        trip_request=request_data,
        destinations=[LocalTransportationCandidate(
            candidate=destination,
            primary_transportation=LocalPrimaryTransportationContext(
                evaluated_options=[
                    LocalTransportationOption(option=primary.options[0])
                ]
            ),
        )],
    )
    local_crew = create_local_transportation_crew(agent=agent, verbose=False)
    local_result = local_crew.kickoff(inputs=local_inputs.to_crew_inputs())
    assert local_result.pydantic == responses["local_transportation"]
    assert [name for name, _ in calls] == [
        "primary_transportation", "local_transportation"
    ]


def test_tool_flow_replenishes_and_researches_per_candidate(agent, request_data, monkeypatch):
    """Real Crew/Flow and bound tools; fake provider/LLM output, no network."""
    from trip_planner.models.research import TravelResearchPolicy
    from trip_planner.tools.web_search import WebSearchTool

    discovery_rounds = []
    primary_calls = []
    local_calls = []

    def fake_search(self, query, max_results=3):
        return json.dumps({
            "status": "ok", "provider": "tavily",
            "retrieved_at": "2026-12-26T00:00:00Z", "results": [{
                "url": "https://example.com/route",
                "title": "Mock route source", "content": "Example route evidence",
            }],
        })

    monkeypatch.setattr(WebSearchTool, "_run", fake_search)

    def execute_task(self, task, context=None, tools=None):
        assert self is agent
        search = next(t for t in task.tools if t.name == "web_search")
        ref = json.loads(search._run("Mock route lookup"))["results"][0]["evidence_id"]
        data = json.loads(task.description.split("INPUT DATA:\n\n", 1)[1].split("\n\nOBJECTIVE:", 1)[0])
        if task.name == "destination_discovery":
            discovery_rounds.append(data)
            cities = [("Muscat", "Oman"), ("Tbilisi", "Georgia")] if len(discovery_rounds) == 1 else [
                ("Tbilisi", "Georgia"), ("Yerevan", "Armenia"),
            ]
            candidates = [candidate(city, country) for city, country in cities]
            for c in candidates:
                c.evidence_ids = [ref]
            response = DestinationDiscoveryResult(candidates=candidates)
        elif task.name == "primary_transportation":
            assert len(data["candidates"]) == 1
            c = data["candidates"][0]
            primary_calls.append(c["city_or_region"])
            assessment = primary_assessment(c["city_or_region"], c["country"], 3)
            option = assessment.options[0]
            option.evidence_ids = [ref]
            option.flight_duration_evidence_ids = [ref]
            option.nonstop_evidence_ids = [ref]
            response = PrimaryTransportationResult(assessments=[assessment])
        else:
            assert len(data["destinations"]) == 1
            c = data["destinations"][0]["candidate"]
            local_calls.append(c["city_or_region"])
            assessment = local_assessment(c["city_or_region"], c["country"])
            assessment.evidence_ids = [ref]
            response = LocalTransportationResult(assessments=[assessment])
        return response.model_dump_json()

    monkeypatch.setattr(Agent, "execute_task", execute_task)
    flow = run_flow(agent, request_data, shortlist_size=2, max_candidates=2,
                    research_policy=TravelResearchPolicy())
    assert len(discovery_rounds) == 2
    assert "Tbilisi, Georgia" in discovery_rounds[1]["previously_considered"]
    assert primary_calls == ["Tbilisi", "Yerevan"]
    assert set(local_calls) == {"Tbilisi", "Yerevan"}
    assert len(flow.state.result.transportation_validation.shortlisted_destinations) == 2
    assert len(flow.state.result.evidence) == 6
    assert all(m["tool_calls"] == {"search": 1} for m in flow.state.metrics)