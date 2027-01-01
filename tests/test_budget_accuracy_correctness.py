"""Hosted beta regressions; no external providers."""
from datetime import date
from decimal import Decimal
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from trip_planner.models.budget import TripCostItem
from trip_planner.models.common import Money
from trip_planner.models.conversation import Capability, ConversationProposal, RouterInput, TripContext
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryReport, ItineraryDay
from trip_planner.models.research import ResearchBudget
from trip_planner.models.specialist import Finding
from trip_planner.services.budget import assess_costs, cost_findings, hotel_budget_findings, normalize_itinerary_costs, safe_hotel_comparison
from trip_planner.services.geographic_resolution import researched_origin_country
from trip_planner.services.research import ResearchSession
from trip_planner.services.structured_output import normalize_retained_proposal, combined_decision
from trip_planner.ui.session_recording import request_outcome

PROMPT = "Give me a concise final trip plan that I can share with my wife."

def money(amount, currency="INR"):
    return Money(amount=amount, currency=currency)

def context():
    return TripContext(origin="Bengaluru", destination="Chikmagalur",
        travel_scope="domestic", duration_days=5,
        constraints={"total_budget": money(60000)})

def item(category, lo, hi=None, currency="INR"):
    return TripCostItem(category=category, minimum=money(lo, currency),
        maximum=money(lo if hi is None else hi, currency), assumption="Family of three")

def costs():
    return [item("accommodation", 28000, 34000), item("transport", 6000, 7500),
            item("meals", 9500, 12000), item("activities", 4000, 6000)]

class CorrectnessTests(TestCase):
    def test_exact_failed_recap_is_repaired_before_validation(self):
        inp = RouterInput(context=context(), recent_messages=[], candidate_names=[],
            available_reports=["itinerary"], message=PROMPT, current_date=date(2027,1,1))
        proposal = ConversationProposal(execution_type="direct_reply", actions=["itinerary"],
            intent_quote=PROMPT, reply="Here is the final plan.")
        fixed = normalize_retained_proposal(proposal, inp)
        decision = combined_decision(fixed, inp.context)
        self.assertEqual(decision.actions, [Capability.ITINERARY])
        self.assertEqual(decision.retained_view, "recap")
        self.assertFalse(decision.context_extraction_required)
        self.assertFalse(decision.reply)
        for modified in (PROMPT + " Also add two days.",
                         "Give me a concise final trip plan that I can share with my wife and add one day"):
            self.assertEqual(normalize_retained_proposal(proposal, inp.model_copy(update={"message": modified})), proposal)
        self.assertEqual(normalize_retained_proposal(proposal, inp.model_copy(update={"available_reports": []})), proposal)

    def test_cost_range_sums_and_status(self):
        result = assess_costs(costs(), money(60000))
        self.assertEqual((result.minimum, result.maximum), (Decimal(47500), Decimal(59500)))
        self.assertEqual(result.status, "within_estimate")
        self.assertEqual(assess_costs(costs(), money(50000)).status, "may_exceed")
        self.assertEqual(assess_costs(costs(), money(45000)).status, "exceeds")
        self.assertEqual(assess_costs(costs(), money(60000,"AED")).status, "unknown")

    def test_incomplete_duplicate_inverted_mixed_currency(self):
        self.assertEqual(assess_costs(costs()[:2], money(60000)).status, "unknown")
        self.assertFalse(assess_costs(costs()[:2]).complete)
        self.assertIsNone(assess_costs(costs() + [costs()[0]]))
        self.assertIsNone(assess_costs([item("transport", 10, 2)]))
        self.assertIsNone(assess_costs(costs() + [item("other", 100, currency="AED")]))
        self.assertIsNone(assess_costs([]))

    def test_replaces_conflicting_prose_with_typed_totals(self):
        report = ItineraryReport(findings=[Finding(title="Old cost", detail="Total INR 58000"),
            Finding(title="Forest access",detail="Check opening hours.")], days=[ItineraryDay(day=1,title="Arrival")], cost_items=costs())
        normalized = normalize_itinerary_costs(report, context())
        self.assertEqual(normalized.days, report.days)
        self.assertNotIn("58000", str(normalized.findings))
        self.assertIn("59,500", normalized.findings[-1].detail)
        self.assertIn("No separate contingency", normalized.findings[-1].detail)
        self.assertEqual(normalize_itinerary_costs(report, context(), budget_only=True).findings[0].title, "Transport")
        self.assertIn("cannot confirm", cost_findings([], context())[0].detail)

    def test_gateway_rate_cannot_establish_full_trip_fit(self):
        h = HotelOption(name="Gateway",location="Chikmagalur",rationale="Fits budget",
            estimated_nightly_price=money(11715),price_basis="starting room tariff",price_evidence_ids=["valid"])
        rows = hotel_budget_findings([h], context())
        self.assertIn("46,860", rows[0].detail)
        self.assertIn("13,140", rows[0].detail)
        self.assertIn("cannot be confirmed", rows[-1].detail)
        report = safe_hotel_comparison(HotelResearchReport(hotels=[h],findings=[
            Finding(title="Gateway",detail="Comfortably fits the entire budget")]), [h],context())
        self.assertNotIn("Comfortably", str(report.findings))
        high = h.model_copy(update={"estimated_nightly_price": money(16000)})
        self.assertIn("exceed", hotel_budget_findings([high],context())[0].detail)
        unknown = h.model_copy(update={"price_evidence_ids":[]})
        self.assertIn("not established", hotel_budget_findings([unknown],context())[0].detail)

    def test_origin_geography_grounded_only_in_qualified_source(self):
        sess = ResearchSession("chat_discovery","test",ResearchBudget())
        def add(text, url):
            data = sess.record("search", {"status":"ok","provider":"tavily","retrieved_at":"today",
                "results":[{"url":url,"title":"Guide","content":text}]})
            sess.model_payload("search",data)
        add("Bengaluru to Chikmagalur, India road trip.", "https://example.org/a")
        self.assertEqual(researched_origin_country(context(),sess), (None,[]))
        add("Departure from Bengaluru, Karnataka, India for a road trip.", "https://example.org/b")
        country, refs = researched_origin_country(context(),sess)
        self.assertEqual(country,"India")
        self.assertEqual(len(refs),1)
        from trip_planner.models.conversation import ConversationState
        from trip_planner.services.conversation import apply_context, prune_evidence
        state = ConversationState(context=context().model_copy(update={"origin_country":country}),
                                  evidence=list(sess.evidence.values()), origin_country_evidence_ids=refs)
        prune_evidence(state)
        self.assertEqual([e.evidence_id for e in state.evidence], refs)
        apply_context(state, state.context.model_copy(update={"origin":"Dubai","origin_country":"United Arab Emirates"}))
        self.assertFalse(state.origin_country_evidence_ids)
        self.assertFalse(state.evidence)
        self.assertNotIn("discovery_geography_text", sess.metrics())
        add("Bengaluru, Canada", "https://example.org/c")
        self.assertEqual(researched_origin_country(context(),sess),(None,[]))

    def test_metrics_outcome_does_not_overstate_accuracy(self):
        self.assertEqual(request_outcome(None),"execution_failed")
        self.assertEqual(request_outcome({"metrics":[{"failed":True}]}),"handled_failure")
        self.assertEqual(request_outcome({"metrics":[{"research_contract_status":"incomplete"}]}),"partial_or_incomplete")
        self.assertEqual(request_outcome({"metrics":[{"budget_estimate_complete":False}]}),"partial_or_incomplete")
        self.assertEqual(request_outcome({"routing":{"execution_type":"clarification"}}),"clarification_or_pending")
        self.assertEqual(request_outcome({"metrics":[]}),"completed_unverified")

@skipUnless(find_spec("crewai"), "CrewAI unavailable")
class FlowRegressionTests(TestCase):
    def test_recap_reuses_plan_without_research(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.conversation import ConversationState
        class Runtime:
            def interpret(self, inp):
                p = ConversationProposal(execution_type="direct_reply",actions=["itinerary"],intent_quote=inp.message,reply="Summary")
                return combined_decision(normalize_retained_proposal(p,inp),inp.context), {}
            def research(self,*args):
                raise AssertionError("Recap must not run research")
        chat = TripConversation(Runtime())
        report = ItineraryReport(days=[ItineraryDay(day=1,title="Arrival"),ItineraryDay(day=2,title="Safari")])
        chat.state = ConversationState(context=context(),reports={"itinerary":report})
        answer = chat.ask(PROMPT)
        self.assertTrue(answer.routing["research_reused"])
        self.assertIn("Safari",answer.reply)
        self.assertEqual(answer.actions,[Capability.ITINERARY])