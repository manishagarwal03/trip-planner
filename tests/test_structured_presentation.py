"""Offline presentation regression cases; no calls to research or model providers."""
from datetime import date
from importlib.util import find_spec
from types import SimpleNamespace
import json
import unittest

from trip_planner.models.conversation import Capability, ConversationState, Message, TripContext
from trip_planner.models.discovery import DiscoveryReport, DiscoveryOption
from trip_planner.models.hotel import HotelOption, HotelResearchReport
from trip_planner.models.plan import ItineraryDay, ItineraryReport
from trip_planner.models.budget import TripCostItem
from trip_planner.services.budget import normalize_itinerary_costs
from trip_planner.services.conversation_presentation import SourceFootnotes, compact_discovery, compact_report
from trip_planner.services.advisor_presentation import project_tables
from trip_planner.services.response_synthesis import (
    advisor_question, report_anchors, safe_request, validate_response, synthesize_once,
)
from scripts.routing_diagnostics import safe_routing
from trip_planner.evaluation.runner import safe_routing as evaluation_routing


def ctx():
    return TripContext(origin="Bengaluru", destination="Chikmagalur",
        duration_days=4, start_date=date(2027, 2, 15), return_date=date(2027, 2, 18),
        travellers={"adults": 2, "children_count": 1, "children_ages": [9]},
        constraints={"total_budget": {"currency": "INR", "amount": 45000}})


def hotel_draft():
    report = HotelResearchReport(hotels=[
        HotelOption(name="Estate A", location="Near town", rationale="Garden and pool.",
                    parking_available=True, vegetarian_breakfast=None, family_friendly=True,
                    limitations=["Child breakfast inclusion is not verified."]),
        HotelOption(name="Estate B", location="Plantation", rationale="Quiet nature stay.",
                    parking_available=False, vegetarian_breakfast=True, family_friendly=None),
    ])
    draft = compact_report(Capability.HOTEL, report, SourceFootnotes(), context=ctx(),
                           message="Family hotels with parking and vegetarian breakfast")
    labels, protected = report_anchors(report)
    return draft, labels, protected


class PresentationTests(unittest.TestCase):
    def test_hotel_table_preserves_per_property_amenities(self):
        draft, labels, _ = hotel_draft()
        answer, presentation = project_tables(draft, labels)
        table = presentation.tables[0]
        self.assertEqual(table.kind, "hotels")
        self.assertEqual([r[0] for r in table.rows], labels)
        self.assertIn("Parking: indicated", table.rows[0][2])
        self.assertIn("Vegetarian breakfast: not verified", table.rows[0][2])
        self.assertIn("Parking: not indicated", table.rows[1][2])
        self.assertIn("Child breakfast inclusion is not verified.", answer)
        self.assertIn("**Bottom line:**", answer)
        self.assertEqual(answer.count(table.markdown()), 1)

    def test_day_and_budget_tables_keep_cost_range_and_negative(self):
        items = [TripCostItem(category=key,
            minimum={"currency":"INR", "amount":amount},
            maximum={"currency":"INR", "amount":amount}, assumption="Whole party")
            for key, amount in (("transport", 6000), ("accommodation", 21000), ("meals", 9000), ("activities", 5000))]
        report = normalize_itinerary_costs(ItineraryReport(days=[
            ItineraryDay(day=1, title="Arrival", activities=["Coffee walk"],
                         transport_notes="Estimated 5 hours", considerations=["No night drive"]),
            ItineraryDay(day=2, title="Forest", activities=["Safari"], considerations=["Check opening hours"]),
        ], cost_items=items), ctx())
        labels, _ = report_anchors(report)
        answer, presentation = project_tables(compact_report(Capability.ITINERARY,
            report, SourceFootnotes(), context=ctx()), labels)
        self.assertEqual([t.kind for t in presentation.tables], ["itinerary", "costs"])
        self.assertIn("No night drive", presentation.tables[0].rows[0][1])
        self.assertIn("Estimated 5 hours", answer)
        self.assertIn("INR 41,000", answer)
        self.assertIn("No separate contingency is included.", answer)
        self.assertIn("not a confirmed trip price", answer)

    def test_cost_only_leads_with_partial_subtotal(self):
        draft = "**Estimated trip cost**\n\n**Transport** — INR 6,000 (illustrative whole-party estimate). Fuel.\n\n**Meals** — INR 9,000 (illustrative whole-party estimate). For three.\n\n**Partial estimated subtotal** — INR 15,000. Overall budget fit cannot be confirmed."
        answer, presentation = project_tables(draft)
        self.assertEqual(presentation.tables[0].kind, "costs")
        self.assertLess(answer.index("Partial estimated subtotal"), answer.index("| Category"))
        self.assertIn("Overall budget fit cannot be confirmed.", answer)
        self.assertNotIn("Estimated total", answer)

    def test_discovery_and_single_recommendation(self):
        draft = "**1. Kabini, India**\nWildlife. Still to verify: driving duration.\n\n**2. Coorg, India**\nCoffee estates.\n\nThese are provisional options; exact availability and total trip cost are not confirmed."
        answer, presentation = project_tables(draft, ["Kabini, India", "Coorg, India"])
        self.assertEqual(presentation.tables[0].kind, "destinations")
        self.assertIn("Still to verify: driving duration.", answer)
        single = "**My provisional recommendation: Kabini, India.**\n\nWildlife."
        self.assertEqual(project_tables(single, ["Kabini, India"]), (single, None))

    def test_unsupported_cells_links_and_unknown_labels_fallback(self):
        draft, labels, _ = hotel_draft()
        for bad, expected in ((draft.replace("Garden and pool.", "Garden | pool."), labels),
                              (draft + "\n\nhttps://example.com", labels),
                              (draft, [])):
            self.assertEqual(project_tables(bad, expected), (bad, None))

    def test_scoped_hotel_comparison_keeps_totals_and_uncertainty(self):
        draft = "**Comparing your shortlisted stays**\n\n**Estate A** — INR 7,000. Occupancy unknown.\n\n**Estate B** — INR 8,000. Parking not indicated.\n\n**Overall value** — Cannot confirm best value."
        answer, presentation = project_tables(draft, ["Estate A", "Estate B"])
        self.assertEqual(presentation.tables[0].kind, "hotel_comparison")
        self.assertIn("Occupancy unknown.", presentation.tables[0].rows[0][1])
        self.assertTrue(answer.endswith("**Bottom line:** Cannot confirm best value."))

    def test_markers_restore_exact_table_and_preserve_anchors(self):
        draft, labels, protected = hotel_draft()
        answer, presentation = project_tables(draft, labels)
        req = safe_request(ConversationState(context=ctx()), "Compare the hotels", answer,
            labels, [x for x in protected if x in answer], fixed_tables=presentation.tables)
        payload = json.loads(req.payload())
        self.assertIn("[[TABLE_1]]", payload["grounded_draft"])
        self.assertNotIn("| Stay |", payload["grounded_draft"])
        raw = json.dumps({"answer": "Here are your options.\n\n[[TABLE_1]]\n\nCheck whether breakfast is included in your room rate.\n\n**Bottom line:** Confirm amenities and room availability for your dates before booking.",
                          "follow_up_question":"What are your exact travel dates?"})
        result, question = validate_response(raw, req)
        self.assertIn(presentation.tables[0].markdown(), result)
        self.assertEqual(question, "")
        for invalid in ("Missing table.", "[[TABLE_1]]\n\n[[TABLE_1]]", "Inline [[TABLE_1]]",
                        "[[TABLE_2]]", "[[TABLE_1]]\n\n| fake | price |"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "invalid_table_marker"):
                    validate_response(json.dumps({"answer": invalid + "\n\n**Bottom line:** Check details."}), req)
        with self.assertRaisesRegex(ValueError, "missing_takeaway"):
            validate_response(json.dumps({"answer":"[[TABLE_1]]"}), req)

    def test_optional_followups_use_confirmed_context_not_required_gate(self):
        for q in ("What are your specific travel dates?", "What is your total budget?",
                  "How many people are travelling?", "Where are you travelling from?"):
            self.assertEqual(advisor_question(q,"Compare hotels",context=ctx()), "")
        q = "Would you prefer an estate with a pool?"
        self.assertEqual(advisor_question(q,"Compare hotels",context=ctx()), q)
        self.assertEqual(advisor_question(q,"Compare hotels",history=[Message(role="assistant",text=q)]), "")
        self.assertEqual(advisor_question(q,"Give me a final trip plan"), "")
        self.assertEqual(advisor_question("Would you like me to create a four-day itinerary?",
            "Plan my trip", completed_actions=["itinerary"]), "")

    def test_safe_diagnostics_are_aggregate_only(self):
        r = {"presentation_table_count": 2, "presentation_takeaway": True,
             "presentation": {"rows": [["secret", "private"]]}}
        for fn in (safe_routing, evaluation_routing):
            self.assertEqual(fn(r), {"presentation_table_count": 2, "presentation_takeaway": True})


@unittest.skipUnless(find_spec("crewai"), "CrewAI not installed")
class PresentationFlowTests(unittest.TestCase):
    def flow(self, metrics=None):
        from trip_planner.flows.conversation import ConversationFlow
        calls = []
        def synthesize(req):
            calls.append(req)
            return None, {"stage": "chat_synthesis", "synthesis_status": "fallback", "synthesis_attempts": 1}
        flow = SimpleNamespace(_presentation=None, _runtime=SimpleNamespace(synthesize=synthesize),
            state=SimpleNamespace(conversation=ConversationState(context=ctx()),
                message="Compare hotels", actions=[Capability.HOTEL], metrics=metrics or [], routing={}, sources=[]))
        return ConversationFlow._present_research, flow, calls

    def test_projection_and_required_question_on_fallback(self):
        present, flow, calls = self.flow()
        draft, labels, protected = hotel_draft()
        answer = present(flow, draft, SourceFootnotes(), labels=labels, protected=protected,
            question="Which dates should I check?")
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(flow._presentation.tables), 1)
        self.assertEqual(flow.state.routing["presentation_table_count"], 1)
        self.assertTrue(flow.state.routing["presentation_takeaway"])
        self.assertTrue(answer.endswith("Which dates should I check?"))

    def test_restricted_and_incomplete_skip_projection_and_synthesis(self):
        for metric in ({"agent_live_calls": {"places": 1}}, {"research_contract_status": "incomplete"}):
            present, flow, calls = self.flow([metric])
            draft, labels, _ = hotel_draft()
            answer = present(flow, draft, SourceFootnotes(), labels=labels)
            self.assertFalse(calls)
            self.assertIsNone(flow._presentation)
            self.assertNotIn("| Stay |", answer)

    def test_deterministic_cost_table_no_extra_llm(self):
        present, flow, calls = self.flow()
        draft = "**Estimated trip cost**\n\n**Transport** — INR 6,000 (illustrative whole-party estimate). Fuel.\n\n**Meals** — INR 9,000 (illustrative whole-party estimate). Food."
        answer = present(flow, draft, SourceFootnotes(), eligible=False,
                         skip_reason="deterministic_budget")
        self.assertFalse(calls)
        self.assertIn("| Category |", answer)
        self.assertEqual(flow.state.routing["synthesis_status"], "skipped")


if __name__ == "__main__":
    unittest.main()