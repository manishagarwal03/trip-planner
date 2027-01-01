"""Regressions for hosted follow-up failures. No provider requests."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from trip_planner.models.common import Money
from trip_planner.models.conversation import Capability, ConversationProposal, ConversationState, RouterInput, TripContext, PendingAction, RouterDecision
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryReport, ItineraryDay
from trip_planner.models.research import ResearchEvidence, ResearchBudget
from trip_planner.models.specialist import Finding
from trip_planner.models.budget import TripCostItem
from trip_planner.services.contextual_followup import local_followup, priced_choice, value_reply, hotel_summaries, matched_hotel
from trip_planner.services.conversation import apply_context, scoped_research_report, DATE_REFERENCE, prune_evidence
from trip_planner.services.conversation_policy import prepare_decision
from trip_planner.services.conversation_presentation import SourceFootnotes, retained_response
from trip_planner.services.structured_output import combined_decision, normalize_retained_proposal
from trip_planner.ui.session_recording import request_outcome

BEST = "Which resort provides the best value for money?"
THERE = "What activities can we do there with our child?"
COST = "Can you give me an approximate cost breakdown for the entire trip?"

def fixture():
    ctx = TripContext(origin="Bengaluru", origin_country="India", destination="Chikmagalur", destination_country="India",
        travel_scope="domestic", duration_days=5, constraints={"total_budget": Money(amount=60000, currency="INR")},
        travellers={"adults":2,"children_count":1,"children_ages":[9]}, accommodation_preferences=["parking"],
        preferences={"dietary_preferences":["vegetarian"]})
    hotels = [HotelOption(name=name, location="Chikmagalur", rationale="Entire trip fits",
        estimated_nightly_price=Money(amount=price,currency="INR"), price_basis="Indicative starting room price",
        family_friendly=True, parking_available=True, vegetarian_breakfast=True,
        amenities=["Children's pool", "Plantation walks"], limitations=["Confirm opening hours."],
        evidence_ids=[f"w{i}"], price_evidence_ids=[f"w{i}"])
        for i, (name, price) in enumerate([("Gateway",11715), ("Siri Nature Roost",8985), ("Trivik",15000)])]
    evidence = [ResearchEvidence(evidence_id=f"w{i}", stage="chat_hotel", scope="hotel", kind="search",
        provider="test", retrieved_at="today", url=f"https://example.com/{i}") for i in range(3)]
    cost_items = [TripCostItem(category=c, minimum=Money(amount=lo,currency="INR"), maximum=Money(amount=hi,currency="INR"),
        assumption="Illustrative whole-party category") for c,lo,hi in (
        ("transport",6000,7500),("accommodation",28000,34000),("meals",9500,12000),("activities",4000,6000))]
    return ConversationState(context=ctx, recent_research_subject="hotel", reports={
        "hotel":HotelResearchReport(hotels=hotels, findings=[Finding(title="Old ranking",detail="All fit comfortably")]),
        "itinerary":ItineraryReport(days=[ItineraryDay(day=1,title="Arrival",activities=["Coffee estate"])],cost_items=cost_items)
    }, evidence=evidence)

class ContextualReuseTests(TestCase):
    def test_best_value_returns_one_and_preserves_shortlist(self):
        s=fixture()
        p, outcome=local_followup(s,BEST)
        self.assertEqual(outcome,"hotel_pick")
        self.assertEqual(p.actions,[Capability.HOTEL])
        foot=SourceFootnotes(); foot.add_evidence(s.evidence)
        answer,reused=retained_response(p,s,s.context,{},foot,message=BEST)
        self.assertTrue(reused)
        self.assertIn("Siri Nature Roost",answer)
        self.assertIn("35,940",answer)
        self.assertIn("24,060",answer)
        self.assertNotIn("Gateway",answer)
        self.assertNotIn("Trivik",answer)
        self.assertNotIn("fits comfortably",answer)
        self.assertEqual(len(s.reports["hotel"].hotels),3)

    def test_missing_rates_no_false_ranking_or_local_bypass(self):
        s=fixture(); s.reports["hotel"].hotels[1].price_evidence_ids=[]
        self.assertIsNone(local_followup(s,BEST)[0])
        text,name=value_reply(s.reports["hotel"].hotels,s.context,SourceFootnotes(),valid_ids={"w0","w1","w2"})
        self.assertIsNone(name)
        self.assertIn("can't identify",text)
        s=fixture(); s.reports["hotel"].hotels[1].family_friendly=False
        self.assertEqual(priced_choice(s.reports["hotel"].hotels,s.context,valid_ids={"w0","w1","w2"}).name,"Gateway")
        s.reports["hotel"].hotels[0].parking_available=False
        self.assertIsNone(priced_choice(s.reports["hotel"].hotels,s.context,valid_ids={"w0","w1","w2"}))

    def test_ambiguous_there_clarifies_not_destination(self):
        s=fixture(); s.recent_hotel_candidate="Siri Nature Roost"
        p,outcome=local_followup(s,THERE)
        self.assertEqual(outcome,"activity_scope_needed")
        self.assertEqual(p.execution_type,"clarification")
        self.assertEqual(p.actions,[])
        self.assertIn("Siri Nature Roost",p.follow_up_question)
        self.assertIn("Chikmagalur",p.follow_up_question)
        decision,_,_=prepare_decision(s,p,THERE,date(2027,1,2))
        self.assertEqual(decision.context,s.context)
        self.assertEqual(decision.follow_up_question,p.follow_up_question)
        s.recent_research_subject="itinerary"
        self.assertIsNone(local_followup(s,THERE)[0])

    def test_clarification_answers_and_no_confirmed_hotel_selection(self):
        s=fixture(); s.activity_reference_pending=True; s.recent_hotel_candidate="Siri Nature Roost"
        p,outcome=local_followup(s,"At the resort")
        self.assertEqual(outcome,"hotel_activities")
        self.assertEqual(p.selected_candidate,"Siri Nature Roost")
        answer,reused=retained_response(p,s,s.context,{},SourceFootnotes(),message="At the resort")
        self.assertTrue(reused)
        self.assertIn("Children's pool",answer)
        self.assertNotIn("Gateway",answer)
        self.assertEqual(s.context.destination,"Chikmagalur")
        p,outcome=local_followup(s,"Around Chikmagalur")
        self.assertEqual(p.research_scope,"activities_only")
        self.assertEqual(outcome,"activity_destination")
        s.recent_hotel_candidate=None
        p,outcome=local_followup(s,"At the resort")
        self.assertEqual(outcome,"activity_scope_needed")
        self.assertIn("Which resort",p.follow_up_question)
        self.assertEqual(local_followup(s,"Gateway")[0].selected_candidate,"Gateway")

    def test_hotel_ordinal_is_not_discovery_selection(self):
        s=fixture()
        p,outcome=local_followup(s,"The second option")
        self.assertEqual(outcome,"hotel_reference")
        self.assertEqual(p.selected_candidate,"Siri Nature Roost")
        decision,_,_=prepare_decision(s,p,"The second option",date(2027,1,2))
        self.assertEqual(decision.context,s.context)
        s.recent_hotel_candidate="Gateway"
        p,outcome=local_followup(s,"The second option")
        self.assertEqual(outcome,"reference_unclear")
        p,outcome=local_followup(s,"The second resort")
        self.assertEqual(p.selected_candidate,"Siri Nature Roost")

    def test_budget_reuses_exact_arithmetic_not_day_plan(self):
        s=fixture(); p,outcome=local_followup(s,COST)
        self.assertEqual(outcome,"budget_recap")
        answer,reused=retained_response(p,s,s.context,{},SourceFootnotes(),message=COST)
        self.assertTrue(reused)
        self.assertIn("47,500",answer)
        self.assertIn("59,500",answer)
        self.assertNotIn("Day 1",answer)
        self.assertEqual(len(s.reports["itinerary"].days),1)
        s.reports["itinerary"].cost_items.pop()
        self.assertIsNone(local_followup(s,COST)[0])

    def test_local_guard_no_pending_new_facts_or_refresh(self):
        s=fixture()
        for m in [BEST+" Check current rates.", THERE+" Also increase budget.", COST+" Add two days."]:
            self.assertIsNone(local_followup(s,m)[0],m)
        s.pending_actions=[PendingAction(action="visa",question="Nationality?",required_field="passport_nationalities",request="Visa")]
        self.assertIsNone(local_followup(s,BEST)[0])
        self.assertIsNone(local_followup(s,THERE)[0])
        s.pending_actions=[]
        s.reports["hotel"].limitations=[DATE_REFERENCE]
        self.assertIsNone(local_followup(s,BEST)[0])

    def test_revision_preserves_shortlist_not_old_budget_judgments(self):
        s=fixture()
        ctx=s.context.model_copy(deep=True);ctx.duration_days=4;ctx.constraints.total_budget=Money(amount=45000,currency="INR")
        removed=apply_context(s,ctx)
        self.assertIn("itinerary",removed)
        self.assertNotIn("hotel",removed)
        self.assertEqual(len(s.reports["hotel"].hotels),3)
        self.assertFalse(s.reports["hotel"].findings)
        self.assertNotIn("Entire trip fits",str(s.reports["hotel"]))
        self.assertTrue(s.evidence)
        self.assertIsNone(s.recent_research_subject)
        ctx=ctx.model_copy(update={"destination":"Kabini"})
        apply_context(s,ctx)
        self.assertNotIn("hotel",s.reports)
        self.assertFalse(s.evidence)

    def test_party_change_still_invalidates_and_live_evidence_blocks_reuse(self):
        s=fixture()
        s.evidence.append(ResearchEvidence(evidence_id="live",stage="chat_hotel",scope="hotel",kind="places",
            provider="test",retrieved_at="today"))
        self.assertEqual(hotel_summaries(s),[])
        self.assertIsNone(local_followup(s,BEST)[0])
        ctx=s.context.model_copy(deep=True)
        ctx.travellers.children_count=2
        self.assertIn("hotel",apply_context(s,ctx))

    def test_activities_scope_does_not_accept_days(self):
        s=fixture(); report=ItineraryReport(findings=[Finding(title="Coffee estate",detail="Prior suggestion")])
        self.assertEqual(scoped_research_report(report,"activities_only").findings,report.findings)
        with self.assertRaises(ValueError):
            scoped_research_report(s.reports["itinerary"],"activities_only")
        self.assertTrue(s.reports["itinerary"].days)

    def test_wire_view_validated_and_unresolved_outcome(self):
        s=fixture(); inp=RouterInput(context=s.context, recent_messages=[], candidate_names=[],available_reports=list(s.reports),
            retained_hotel_names=["Gateway","Siri Nature Roost","Trivik"],message="Which hotel is best?",current_date=date(2027,1,2))
        p=ConversationProposal(execution_type="direct_reply",actions=["hotel"],intent_quote=inp.message,
                               retained_view="hotel_pick",selected_candidate="Gateway",reply="Pick Gateway")
        normalized=normalize_retained_proposal(p,inp)
        decision=combined_decision(normalized,inp.context)
        self.assertEqual(decision.retained_view,"hotel_pick")
        self.assertEqual(decision.selected_candidate,"Gateway")
        self.assertEqual(decision.execution_type,"specialist")
        self.assertEqual(request_outcome({"metrics":[],"routing":{"reference_outcome":"value_unresolved"}}),"partial_or_incomplete")

@skipUnless(find_spec("crewai"),"CrewAI unavailable")
class FlowContextualReuseTests(TestCase):
    def test_value_then_clarify_then_resort_activity_zero_calls(self):
        from trip_planner.flows.conversation import TripConversation
        class Runtime:
            def interpret(self, inp): raise AssertionError("Local follow-up should not call router")
            def research(self,*args): raise AssertionError("Local follow-up should not research")
            def synthesize(self,*args): raise AssertionError("Local follow-up should not synthesize")
        chat=TripConversation(Runtime()); chat.state=fixture()
        result=chat.ask(BEST)
        self.assertIn("Siri Nature Roost",result.reply)
        self.assertEqual(chat.state.recent_hotel_candidate,"Siri Nature Roost")
        self.assertTrue(result.routing["research_reused"])
        result=chat.ask(THERE)
        self.assertEqual(result.routing["execution_type"],"clarification")
        self.assertTrue(chat.state.activity_reference_pending)
        result=chat.ask("At the resort")
        self.assertIn("Children's pool",result.reply)
        self.assertFalse(chat.state.activity_reference_pending)
        self.assertEqual(chat.state.context.destination,"Chikmagalur")
        self.assertEqual(len(chat.state.reports["hotel"].hotels),3)
        self.assertIn("59,500",chat.ask(COST).reply)

    def test_destination_activities_scope_preserves_day_plan(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.services.research import ResearchSession
        class Runtime:
            def interpret(self,inp): raise AssertionError("Local clarification answer should not reroute")
            def research(self,action,inp):
                assert action==Capability.ITINERARY
                assert inp.research_scope=="activities_only"
                assert "Chikmagalur" in inp.message
                return ItineraryReport(findings=[Finding(title="Coffee plantation",detail="Earlier option")]), ResearchSession("test","test",ResearchBudget()), {"stage":"chat_itinerary"}
        chat=TripConversation(Runtime()); chat.state=fixture()
        chat.state.activity_reference_pending=True
        old=chat.state.reports["itinerary"].model_copy(deep=True)
        result=chat.ask("Around Chikmagalur")
        self.assertIn("Coffee plantation",result.reply)
        self.assertEqual(chat.state.reports["itinerary"],old)