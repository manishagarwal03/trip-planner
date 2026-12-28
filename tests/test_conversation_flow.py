"""Real Flow routing with a fake LLM/tool runtime; no charged calls."""
from trip_planner.flows.conversation import TripConversation
from trip_planner.models.conversation import (Capability, DiscoveryOption, DiscoveryReport,
    Finding, SpecialistReport, RouterDecision, ContextUpdate)
from trip_planner.models.hotel import HotelResearchReport, HotelOption
from trip_planner.models.visa import VisaResearchReport
from trip_planner.models.plan import ItineraryReport
from trip_planner.models.research import ResearchBudget
from trip_planner.services.research import ResearchSession


class FakeRuntime:
    def __init__(self):
        self.actions = []

    def interpret(self, task_input):
        message = task_input.message
        updates, actions = [], []
        def update(field, values, quote):
            updates.append(ContextUpdate(field=field, values=values, quote=quote))
        if message == "Suggest destinations from Dubai":
            update("origin", ["Dubai"], "from Dubai")
            actions = [Capability.DISCOVERY]
        elif message == "Suggest Tbilisi hotels":
            update("destination", ["Tbilisi"], "Tbilisi")
            actions = [Capability.HOTEL]
        elif message == "Do we need a visa?":
            actions = [Capability.VISA]
        elif message == "Indian":
            update("passport_nationalities", ["Indian"], "Indian")
        elif message == "Five days":
            update("duration_days", ["5"], "Five days")
        elif message == "Create an itinerary":
            actions = [Capability.ITINERARY]
        return RouterDecision(updates=updates, actions=actions, intent_quote=message if actions else "",
            reply="Understood.", follow_up_question="Would you like more suggestions?",
            resume_pending=message == "Indian"), {"stage": "understand_turn"}

    def research(self, action, task_input):
        self.actions.append(action)
        s = ResearchSession(f"chat_{action.value}", "test", ResearchBudget())
        if action == Capability.DISCOVERY:
            report = DiscoveryReport(candidates=[DiscoveryOption(city_or_region="Tbilisi",
                country="Georgia", rationale="Mountains")])
        elif action == Capability.HOTEL:
            ref = s.record("search", {
                "status": "ok", "provider": "tavily", "retrieved_at": "test",
                "results": [{"url": "https://example.com/hotel", "content": "fixture"}],
            })["results"][0]["evidence_id"]
            report = HotelResearchReport(hotels=[HotelOption(
                name="Example Hotel", location="Central Tbilisi", rationale="Family base",
                parking_available=True, evidence_ids=[ref, "invented"])],
                follow_up_question="Would you like the hotels you requested?")
        elif action == Capability.VISA:
            report = VisaResearchReport(findings=[Finding(title="Example", detail="Provisional")])
        elif action == Capability.ITINERARY:
            report = ItineraryReport(findings=[Finding(title="Example", detail="Provisional")])
        else:
            report = SpecialistReport(findings=[Finding(title="Example", detail="Provisional")])
        return report, s, {"stage": f"chat_{action.value}"}


def test_conversation_routes_only_needed_capability():
    runtime = FakeRuntime()
    chat = TripConversation(runtime)
    assert "Tbilisi" in chat.ask("Suggest destinations from Dubai").reply
    assert chat.ask("Suggest Tbilisi hotels").actions == [Capability.HOTEL]
    assert isinstance(chat.state.reports["hotel"], HotelResearchReport)
    assert chat.state.reports["hotel"].hotels[0].name == "Example Hotel"
    assert "Example Hotel" in chat.state.history[-1].text
    assert "https://example.com/hotel" in chat.state.history[-1].text
    assert "invented" not in chat.state.history[-1].text
    assert "Would you like" not in chat.state.history[-1].text
    assert chat.state.reports["hotel"].hotels[0].parking_available is True
    assert chat.state.context.origin == "Dubai"
    assert chat.state.context.destination == "Tbilisi"
    visa = chat.ask("Do we need a visa?")
    assert not visa.actions and "passport" in visa.reply
    assert chat.ask("Indian").actions == [Capability.VISA]
    assert "eligibility remains unresolved" in chat.state.history[-1].text
    assert "hotel" in chat.state.reports
    assert not chat.state.pending_actions
    assert not chat.ask("Five days").actions
    assert chat.ask("Create an itinerary").actions == [Capability.ITINERARY]
    assert runtime.actions == [Capability.DISCOVERY, Capability.HOTEL,
                               Capability.VISA, Capability.ITINERARY]
    chat.reset()
    assert chat.state.context.destination is None
    assert not chat.state.history


def test_exact_greeting_skips_router_and_specialist():
    class NoCalls:
        def interpret(self, task_input):
            raise AssertionError("Greeting should not invoke the LLM")

        def research(self, action, task_input):
            raise AssertionError("Greeting should not invoke a specialist")

    chat = TripConversation(NoCalls())
    result = chat.ask("Hi, how are you?")
    assert "Hello" in result.reply
    assert result.actions == []
    assert result.metrics[0]["local_reply"] is True


def test_direct_places_bypasses_flow_and_does_not_store_provider_output():
    from unittest.mock import patch
    from datetime import datetime, timezone
    from trip_planner.services.maps_places import MapsPlacesResponse
    from trip_planner.services.direct_lookup import DirectLookupSession
    runtime = FakeRuntime()
    chat = TripConversation(runtime, direct_lookups=DirectLookupSession(maps_limit=1))
    fixture = MapsPlacesResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
                                summary="SPECIFIC PROVIDER FIXTURE", sources=[])
    with patch("trip_planner.services.direct_lookup.search_places", return_value=fixture) as provider:
        result = chat.ask('/places "Hotels in Tbilisi, Georgia"')
        assert result.routing["llm_bypassed"]
        assert "SPECIFIC PROVIDER FIXTURE" in result.reply
        assert not chat.state.history
        assert not chat.state.reports
        assert not runtime.actions
        chat.reset()
        assert chat.ask('/places "Hotels in Tbilisi, Georgia"').metrics[0]["status"] == "denied"
        provider.assert_called_once()


def test_concierge_selects_live_route_without_specialist_or_provider_history():
    import json
    from datetime import datetime, timezone
    from unittest.mock import patch
    from trip_planner.services.maps_route import MapsRouteResponse
    from trip_planner.services.direct_lookup import DirectLookupSession

    message = "How long to drive from Tbilisi, Georgia to Kazbegi, Georgia?"

    class Runtime:
        def interpret(self, task_input):
            assert "route" in task_input.available_live_tools
            return RouterDecision(execution_type="tool", tool_name="route",
                tool_arguments=json.dumps({"origin": "Tbilisi, Georgia",
                    "destination": "Kazbegi, Georgia", "travel_mode": "DRIVE"}),
                response_mode="llm_synthesis", intent_quote=message, actions=["transport"]), {
                    "stage": "understand_turn", "token_usage": {"successful_requests": 1}}
        def research(self, *args):
            raise AssertionError("Specialist should not run")

    fixture = MapsRouteResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
        origin="Tbilisi, Georgia", destination="Kazbegi, Georgia", travel_mode="DRIVE",
        distance_meters=152000, duration_seconds=10766, warnings=["PROVIDER_FIXTURE"])
    chat = TripConversation(Runtime(), direct_lookups=DirectLookupSession(maps_limit=1))
    with patch("trip_planner.services.direct_lookup.compute_route", return_value=fixture) as provider:
        result = chat.ask(message)
        provider.assert_called_once()
    assert result.routing["direct_lookup"] == "route"
    assert result.routing["llm_bypassed"] is False
    assert result.routing["response_mode_applied"] == "direct_render"
    assert "PROVIDER_FIXTURE" in result.reply
    assert "PROVIDER_FIXTURE" not in chat.state.model_dump_json()
    assert not chat.state.reports


def test_invalid_concierge_tool_request_asks_without_provider_or_specialist():
    from unittest.mock import patch
    class Runtime:
        def interpret(self, task_input):
            return RouterDecision(execution_type="tool", tool_name="route", tool_arguments="{}",
                                  intent_quote=task_input.message, actions=["transport"]), {}
        def research(self, *args):
            raise AssertionError("Invalid lookup must not run specialist")
    chat = TripConversation(Runtime())
    with patch("trip_planner.services.direct_lookup.compute_route") as provider:
        result = chat.ask("How long is the drive?")
        provider.assert_not_called()
    assert result.routing["lookup_rejected"]
    assert not result.actions


def test_specialist_live_output_is_user_visible_but_not_retained():
    from trip_planner.services.live_research import LiveToolPolicy, LiveResearchSession
    from trip_planner.services.direct_lookup import DirectLookupSession
    from trip_planner.services.maps_places import MapsPlacesResponse, MapsPlaceSource
    from datetime import datetime, timezone
    from unittest.mock import patch

    class Runtime(FakeRuntime):
        def research_with_live_tools(self, action, task_input, shared, policy, state):
            self.actions.append(action)
            session = ResearchSession("chat_hotel", "test", ResearchBudget())
            session.live = LiveResearchSession(session, shared, policy, action, state, task_input.message)
            data = session.live.places("family hotels in Tbilisi, Georgia")
            ref = data["sources"][0]["evidence_id"]
            result = HotelResearchReport(findings=[Finding(title="LIVE_FIXTURE_TITLE",
                        detail="LIVE_FIXTURE_DETAILS", evidence_ids=[ref])])
            return result, session, {"stage": "chat_hotel", **session.live.metrics()}

    result = MapsPlacesResponse(status="ok", retrieved_at=datetime.now(timezone.utc),
        summary="LIVE_FIXTURE_SUMMARY [0]", sources=[MapsPlaceSource(index=0, place_id="fixture",
        place_url="https://maps.google.com/maps?cid=987")])
    shared = DirectLookupSession(maps_limit=1)
    runtime = Runtime()
    chat = TripConversation(runtime, direct_lookups=shared,
        live_policy=LiveToolPolicy(maps=True, no_model_training_confirmed=True))
    with patch("trip_planner.services.live_research.search_places", return_value=result) as provider:
        turn = chat.ask("Suggest Tbilisi hotels")
        assert turn.routing["specialist_live_lookup"]
        assert turn.routing["response_mode_applied"] == "llm_synthesis"
        assert "LIVE_FIXTURE_DETAILS" in turn.reply
        assert "https://maps.google.com/maps?cid=987" in turn.reply
        assert "LIVE_FIXTURE" not in chat.state.model_dump_json()
        assert not chat.state.evidence
        assert not chat.state.reports
        assert shared.calls["places"] == 1
        chat.reset()
        assert chat.ask('/places "Hotels in Tbilisi"').metrics[0]["status"] == "denied"
        provider.assert_called_once()