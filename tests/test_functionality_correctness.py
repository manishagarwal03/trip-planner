"""Phase 4B.1 UI regressions. Synthetic proposals only; no paid API calls."""
from datetime import date
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from trip_planner.models.conversation import (
    Capability, ConversationProposal, ConversationState, TripContext, Finding,
)
from trip_planner.models.transportation import TransportationReport, LocalMobilityOption, RegionalJourney
from trip_planner.models.plan import ItineraryReport, ItineraryDay
from trip_planner.services.conversation import apply_context, merge_retained_report, supporting_findings
from trip_planner.services.conversation_policy import (
    prepare_decision, partial_context_on_block, context_clarification,
    can_plan_provisionally, explicit_same_month_range,
)
from trip_planner.services.structured_output import combined_decision, validate_context_rows, explicit_setup_rows

TODAY = date(2026, 12, 29)

def propose(message, rows=(), action="discovery", material=True):
    return ConversationProposal(execution_type="specialist", actions=[action],
        intent_quote=message, material_context_change=material, updates=list(rows))

def row(field, values, quote):
    return {"field": field, "values": values, "quote": quote}

def interpret(message, rows=(), action="discovery", ctx=None, material=True):
    ctx = ctx or TripContext()
    p = propose(message, rows, action, material)
    updates, rejected = validate_context_rows(p, message, context=ctx)
    intent = combined_decision(p, ctx, validated=updates, rejected=rejected)
    d, _, diag = prepare_decision(ConversationState(context=ctx), intent, message,
                                 TODAY, split=True, pre_rejected=rejected)
    return intent, d.context, diag

class ContextCorrectness(TestCase):
    def test_ui_family_budget_and_preferences(self):
        msg = ("We are two adults and a nine-year-old child. Our budget is 12,000 AED. "
               "We enjoy nature, mountains and adventure. We are vegetarian.")
        _, ctx, diag = interpret(msg, [
            row("total_budget", ["12,000 AED"], "Our budget is 12,000 AED"),
            row("preferred_activities", ["nature", "mountains", "adventure"],
                "We enjoy nature, mountains and adventure")],
            ctx=TripContext(origin="Dubai", duration_days=5))
        self.assertFalse(diag["rejected_updates"])
        self.assertEqual(ctx.constraints.total_budget.amount, 12000)
        self.assertEqual(ctx.constraints.total_budget.currency, "AED")
        self.assertEqual(ctx.party_size, 3)
        self.assertEqual(ctx.travellers.children_ages, [9])
        self.assertEqual(ctx.preferences.dietary_preferences, ["vegetarian"])
        self.assertEqual(ctx.preferences.preferred_activities, ["nature", "mountains", "adventure"])

    def test_literal_family_vacation_saves_style(self):
        _, ctx, diag = interpret("I want to plan a five-day family vacation from Dubai.")
        self.assertEqual(ctx.preferences.travel_style, "family")

    def test_no_individual_budget_repair(self):
        for msg in ("Our budget is 12000 AED per person.", "Our budget is 12000 AED or 14000 AED.",
                    "Our budget is not 12000 AED.", "Our hotel budget is 12000 AED.",
                    "Our budget is 12,00 AED.", "Our budget is 12000 AED to 15000 AED."):
            with self.subTest(msg=msg):
                self.assertFalse(any(r.field == "total_budget" for r in explicit_setup_rows(propose(msg), msg)))

    def test_budget_failure_keeps_independent_fields(self):
        msg = "We enjoy nature. Our budget is flexible."
        old = TripContext(origin="Dubai", duration_days=5)
        _, ctx, diag = interpret(msg, [row("total_budget", ["12000", "AED"], "Our budget is flexible"),
            row("preferred_activities", ["nature"], "We enjoy nature")], ctx=old)
        safe, kept = partial_context_on_block(old, ctx, diag["applied_fields"], diag["rejected_updates"])
        self.assertEqual(safe.preferences.preferred_activities, ["nature"])
        self.assertIsNone(safe.constraints.total_budget)
        self.assertEqual(kept, ["preferred_activities"])
        self.assertIn("total budget", context_clarification(diag["rejected_updates"]))

    def test_material_rejection_does_not_authorize_provisional_planning(self):
        old = TripContext(destination="Georgia", duration_days=5)
        msg = "Create a relaxed five-day itinerary"
        intent, _, _ = interpret(msg, action="itinerary", ctx=old)
        self.assertFalse(can_plan_provisionally(intent, old, msg, [{"field":"start_date"}]))

    def test_atomic_groups_rolled_back(self):
        old = TripContext(origin="Dubai", duration_days=5, travellers={"adults":2,"children_count":1,"children_ages":[9]})
        new = TripContext(origin="Dubai", duration_days=4, start_date=date(2027,2,15),
                          travellers={"adults":3}, preferences={"travel_style":"family"})
        ctx, kept = partial_context_on_block(old, new,
            ["duration_days","start_date","adults","travel_style"],
            [{"field":"return_date"},{"field":"children_count"}])
        self.assertEqual(ctx.travellers, old.travellers)
        self.assertEqual(ctx.duration_days, 5)
        self.assertIsNone(ctx.start_date)
        self.assertEqual(kept, ["travel_style"])

    def test_failed_material_revision_rolls_back_confirmed_party_and_derived_total(self):
        old = TripContext(origin="Dubai", destination="Tbilisi",
            destination_country="Georgia", duration_days=5,
            travellers={"adults":2,"children_count":1,"children_ages":[9]})
        msg = "Change to 3 adults and new dates; compare hotels"
        _, proposed, diag = interpret(msg, [
            row("adults", ["3"], "3 adults"),
            row("start_date", ["2027-02-15"], "departing February 15")],
            "hotel", ctx=old)
        self.assertEqual(proposed.travellers.adults, 3)
        self.assertEqual(proposed.party_size, 4)
        self.assertTrue(diag["rejected_updates"])
        actual, kept = partial_context_on_block(old, proposed,
            diag["applied_fields"], diag["rejected_updates"])
        self.assertEqual(actual, old)
        self.assertFalse(kept)

    def test_initial_independent_party_facts_are_retained_on_budget_failure(self):
        old = TripContext(origin="Dubai", duration_days=5)
        proposed = TripContext(origin="Dubai", duration_days=5, party_size=3,
            travellers={"adults":2,"children_count":1,"children_ages":[9]},
            preferences={"preferred_activities":["nature"]})
        actual, kept = partial_context_on_block(old, proposed,
            ["adults","children_count","children_ages","party_size","preferred_activities"],
            [{"field":"total_budget","reason":"ValueError"}])
        self.assertEqual(actual, proposed)
        self.assertEqual(set(kept), {"adults","children_count","children_ages","party_size","preferred_activities"})

    def test_same_month_date_range_is_atomic(self):
        msg = "We want to travel from 15 to 19 February 2027. Find suitable return flights."
        _, ctx, diag = interpret(msg, [
            row("start_date", ["2027-02-15"], "from 15"),
            row("return_date", ["2027-02-19"], "19 February 2027")], "transport")
        self.assertEqual((ctx.start_date, ctx.return_date), (date(2027,2,15),date(2027,2,19)))
        self.assertFalse(diag["rejected_updates"])

    def test_ambiguous_invalid_or_negated_range_not_repaired(self):
        for msg in ("from 19 to 15 February 2027", "from 29 to 30 February 2027",
                    "maybe from 15 to 19 February 2027", "from 15 to 19 February 2027 or March",
                    "from 15 to 19 February 2027, not confirmed"):
            self.assertIsNone(explicit_same_month_range(msg))

    def test_uae_residence_document_not_passport_inference(self):
        msg = "We are Indian passport holders with UAE Golden Visas. Do we need a visa?"
        _, ctx, diag = interpret(msg, [row("passport_nationalities", ["India"], "Indian passport holders")], "visa")
        self.assertEqual(ctx.residence_country, "United Arab Emirates")
        self.assertEqual(ctx.residence_status, "UAE Golden Visa")
        self.assertEqual(ctx.passport_nationalities, ["India"])
        self.assertFalse(diag["rejected_updates"])

    def test_itinerary_pace_inflection(self):
        msg = "This itinerary looks hectic. Reduce the driving and make it more relaxing."
        _, ctx, diag = interpret(msg, action="itinerary")
        self.assertEqual(ctx.itinerary_pace, "relaxed")
        self.assertFalse(diag["rejected_updates"])

    def test_provisional_plan_guard(self):
        msg = "Create a relaxed five-day itinerary considering our flight timings, interests and local transportation."
        old = TripContext(destination="Georgia", duration_days=5)
        intent, _, diag = interpret(msg, action="itinerary", ctx=old)
        self.assertTrue(can_plan_provisionally(intent, old, msg, diag["rejected_updates"], intent.updates))
        for text in ("Create a six-day itinerary", "Change the destination and create an itinerary",
                     "Create an itinerary with new flights", "Create an itinerary under a new budget"):
            self.assertFalse(can_plan_provisionally(intent, old, text, []))
        self.assertFalse(can_plan_provisionally(intent, old, msg, [{"field":"total_budget"}]))
        self.assertFalse(can_plan_provisionally(intent, TripContext(), msg, []))

class ReportCorrectness(TestCase):
    def test_transport_followup_keeps_existing_sections(self):
        initial = TransportationReport(
            local_mobility_options=[LocalMobilityOption(mode="taxi",description="City taxis",convenience="high")],
            regional_journeys=[RegionalJourney(origin="Tbilisi",destination="Kazbegi",recommended_mode="private_transfer")],
            restrictions=[Finding(title="Mountain roads", detail="Check current conditions", evidence_ids=["old"])])
        current = TransportationReport(restrictions=[
            Finding(title="Mountain roads",detail="Confirm seasonal restrictions",evidence_ids=["new"]),
            Finding(title="Rental permission",detail="Check contract")])
        merged = merge_retained_report(initial,current)
        self.assertEqual(merged.local_mobility_options, initial.local_mobility_options)
        self.assertEqual(merged.regional_journeys, initial.regional_journeys)
        self.assertEqual(len(merged.restrictions),2)
        self.assertEqual(merged.restrictions[0].evidence_ids,["new"])
        self.assertEqual(initial.restrictions[0].evidence_ids,["old"])
        state=ConversationState(context=TripContext(destination="Georgia"),reports={"transport":merged})
        self.assertTrue(any("Kazbegi" in f.title for f in supporting_findings(state,Capability.ITINERARY)))
        self.assertIn("transport",apply_context(state,TripContext(destination="Armenia")))

    def test_itinerary_replaces_whole_schedule(self):
        old=ItineraryReport(days=[ItineraryDay(day=1,title="Old"),ItineraryDay(day=2,title="Old day 2")])
        new=ItineraryReport(days=[ItineraryDay(day=1,title="New")])
        self.assertEqual(merge_retained_report(old,new),new)

@skipUnless(find_spec("crewai"), "CrewAI not installed in this test environment")
class FlowCorrectness(TestCase):
    def test_blocked_turn_keeps_independent_valid_updates(self):
        from trip_planner.flows.conversation import ConversationFlow
        msg="We enjoy nature. Our budget is flexible."
        ctx=TripContext(origin="Dubai",duration_days=5)
        intent, _, _ = interpret(msg, [
            row("total_budget",["12000","AED"],"Our budget is flexible"),
            row("preferred_activities",["nature"],"We enjoy nature")],ctx=ctx)
        class Runtime:
            def interpret(self, _):
                return intent, {"stage":"understand_turn"}
            def research(self,*args):
                raise AssertionError("Blocked turn must not research")
        flow=ConversationFlow(Runtime(),ConversationState(context=ctx),msg,current_date=TODAY)
        flow.kickoff()
        self.assertEqual(flow.state.conversation.context.preferences.preferred_activities,["nature"])
        self.assertIsNone(flow.state.conversation.context.constraints.total_budget)
        self.assertFalse(flow.state.actions)
        self.assertTrue(flow.state.routing["context_extraction_failed"])

    def test_false_material_flag_does_not_block_existing_itinerary(self):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.models.research import ResearchBudget
        from trip_planner.services.research import ResearchSession
        from trip_planner.services.live_research import LiveToolPolicy
        msg = "Create a relaxed five-day itinerary considering our flight timings, interests and local transportation."
        ctx = TripContext(origin="Dubai", destination="Tbilisi", destination_country="Georgia", duration_days=5)
        intent, _, _ = interpret(msg, action="itinerary", ctx=ctx)
        class Runtime:
            def interpret(self, _):
                return intent, {"stage":"understand_turn"}
            def research_with_live_tools(self, *args):
                raise AssertionError("Provisional itinerary must not use live tools")
            def research(self, action, inp):
                assert inp.context.itinerary_pace == "relaxed"
                return ItineraryReport(days=[ItineraryDay(day=1,title="Arrival")]), ResearchSession("itinerary","test",ResearchBudget()), {"stage":"chat_itinerary"}
        chat = TripConversation(Runtime(), current_date=TODAY,
            live_policy=LiveToolPolicy(maps=True, no_model_training_confirmed=True))
        chat.state.context = ctx
        result = chat.ask(msg)
        self.assertEqual(result.actions,["itinerary"])
        self.assertTrue(result.routing["context_provisional_itinerary"])
        self.assertIn("provisional itinerary",result.reply)