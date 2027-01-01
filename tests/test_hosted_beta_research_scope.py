"""Phase 5D.2: scoped follow-up and domestic expansion regressions."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from trip_planner.models.conversation import (
    Capability, ConversationProposal, ConversationState, Finding, RouterDecision,
    RouterInput, TripContext, TurnDecision,
)
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.models.visa import VisaResearchReport
from trip_planner.services.conversation import (
    domestic_trip, resolve_route, retained_hotel_names, scoped_research_report, supporting_findings,
)
from trip_planner.services.structured_output import normalize_research_proposal, normalize_retained_proposal


def fixture_state():
    return ConversationState(
        context=TripContext(origin="Bengaluru", origin_country="India",
                            destination="Chikkamagaluru", destination_country="India",
                            travel_scope="domestic", duration_days=4),
        reports={
            "hotel": HotelResearchReport(hotels=[
                HotelOption(name=name, location="Chikkamagaluru", rationale="Family resort")
                for name in ("Trivik", "Java Rain", "The Serai")]),
            "itinerary": ItineraryReport(days=[ItineraryDay(day=1, title="Arrival")]),
            "visa": VisaResearchReport(findings=[Finding(title="Entry", detail="Not part of cost estimate")]),
        })


class ResearchScopeTests(TestCase):
    def test_domestic_complete_excludes_implicit_visa(self):
        ctx = fixture_state().context
        actions, pending = resolve_route(TurnDecision(context=ctx, actions=[Capability.COMPLETE]))
        self.assertEqual(set(actions), {Capability.TRANSPORT, Capability.HOTEL, Capability.ITINERARY})
        self.assertFalse(pending)
        _, pending = resolve_route(TurnDecision(context=ctx, actions=[Capability.COMPLETE, Capability.VISA]))
        self.assertEqual([p.action for p in pending], [Capability.VISA])

    def test_conflicting_country_facts_do_not_skip_visa(self):
        ctx = fixture_state().context.model_copy(update={"destination_country": "Georgia"})
        self.assertFalse(domestic_trip(ctx))
        _, pending = resolve_route(TurnDecision(context=ctx, actions=[Capability.COMPLETE]))
        self.assertIn(Capability.VISA, [p.action for p in pending])

    def test_cost_scope_normalizes_complete_to_itinerary(self):
        ctx = fixture_state().context
        p = ConversationProposal(actions=["complete"], execution_type="specialist",
            research_scope="budget_estimate", intent_quote="Estimate total trip cost")
        normalized = normalize_research_proposal(p, ctx)
        self.assertEqual(normalized.actions, [Capability.ITINERARY])
        self.assertEqual(normalized.research_scope, "budget_estimate")
        self.assertEqual(normalize_research_proposal(p.model_copy(update={"research_scope": "unknown"}), ctx).research_scope, "")

    def test_value_followup_uses_prior_names_and_scoped_findings(self):
        state = fixture_state()
        names = retained_hotel_names(state)
        message = "Which resort provides best value for money?"
        p = ConversationProposal(actions=["hotel"], execution_type="specialist", intent_quote=message)
        inp = RouterInput(context=state.context, message=message, current_date=date(2027,1,1),
            recent_messages=[], candidate_names=[], available_reports=list(state.reports), retained_hotel_names=names)
        p = normalize_retained_proposal(p, inp)
        self.assertEqual(p.research_scope, "hotel_compare")
        self.assertEqual(names, ["Trivik", "Java Rain", "The Serai"])
        self.assertEqual(len(supporting_findings(state, Capability.HOTEL, research_scope=p.research_scope)), 3)
        self.assertFalse(supporting_findings(state, Capability.HOTEL))

    def test_budget_guard_is_narrow_and_does_not_override_full_plan(self):
        state = fixture_state()
        for message, expected in [
            ("What is the approximate total trip cost?", [Capability.ITINERARY]),
            ("What is the approximate total trip cost? Also plan the entire trip.", [Capability.COMPLETE]),
        ]:
            p = ConversationProposal(actions=["complete"], execution_type="specialist", intent_quote=message)
            task = RouterInput(context=state.context, message=message, current_date=date(2027,1,1),
                recent_messages=[], candidate_names=[], available_reports=list(state.reports))
            self.assertEqual(normalize_retained_proposal(p, task).actions, expected)

    def test_new_hotel_is_rejected_from_scoped_report(self):
        state = fixture_state()
        p = HotelResearchReport(hotels=[HotelOption(name="Unrelated", location="Other", rationale="New")])
        with self.assertRaises(ValueError):
            scoped_research_report(p, "hotel_compare", retained_hotel_names(state))
        original = state.reports["hotel"].model_copy(deep=True)
        result = scoped_research_report(HotelResearchReport(findings=[
            Finding(title="Provisional recommendation", detail="Compare Trivik and Java Rain when dates are known.")]),
            "hotel_compare", retained_hotel_names(state))
        self.assertTrue(result.findings)
        self.assertEqual(state.reports["hotel"], original)

    def test_cost_uses_hotel_transport_only_and_no_days(self):
        state = fixture_state()
        findings = supporting_findings(state, Capability.ITINERARY, research_scope="budget_estimate")
        self.assertEqual(len(findings), 3)
        self.assertFalse(any("Entry" in f.title for f in findings))
        old = state.reports["itinerary"]
        scoped = scoped_research_report(ItineraryReport(days=old.days, findings=[
            Finding(title="Cost", detail="Illustrative family estimate")]), "budget_estimate")
        self.assertEqual(scoped.days, [])
        self.assertEqual(len(old.days), 1)
        self.assertTrue(scoped.findings)


@skipUnless(find_spec("crewai"), "CrewAI unavailable")
class ResearchScopeFlowTests(TestCase):
    def test_scoped_turns_preserve_original_reports(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession

        class Runtime:
            def __init__(self):
                self.calls = []
            def interpret(self, inp):
                scope = "budget_estimate" if "cost" in inp.message else "hotel_compare"
                action = Capability.ITINERARY if scope == "budget_estimate" else Capability.HOTEL
                return RouterDecision(actions=[action], intent_quote=inp.message, research_scope=scope), {}
            def research(self, action, inp):
                self.calls.append((action, inp))
                report = (ItineraryReport(findings=[Finding(title="Cost", detail="Illustrative family estimate")])
                    if action == Capability.ITINERARY else HotelResearchReport(findings=[
                        Finding(title="Best fit", detail="Trivik provisionally; comparable pricing is unavailable.")]))
                return report, ResearchSession("test", "test", ResearchBudget()), {}

        rt = Runtime()
        chat = TripConversation(rt)
        chat.state = fixture_state()
        old = chat.state.model_copy(deep=True)
        hotel = chat.ask("Which resort provides best value for money?")
        self.assertEqual(hotel.actions, [Capability.HOTEL])
        self.assertEqual(rt.calls[0][1].retained_hotel_names, retained_hotel_names(old))
        self.assertEqual(chat.state.reports["hotel"], old.reports["hotel"])
        budget = chat.ask("What is the approximate total trip cost?")
        self.assertEqual(budget.actions, [Capability.ITINERARY])
        self.assertEqual(chat.state.reports["itinerary"], old.reports["itinerary"])
        self.assertEqual(len(rt.calls), 2)
