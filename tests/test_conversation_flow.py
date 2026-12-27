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
