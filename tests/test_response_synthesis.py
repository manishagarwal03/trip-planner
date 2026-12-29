"""Tests for the one-call, tool-free response layer. No paid provider requests."""
from datetime import date
import importlib.util
import json
import unittest

from trip_planner.models.conversation import (
    Capability, CombinedTurnDecision, ConversationState, Message, TripContext,
)
from trip_planner.models.discovery import DiscoveryOption, DiscoveryReport
from trip_planner.models.research import ResearchBudget
from trip_planner.models.hotel import HotelResearchReport, HotelOption
from trip_planner.models.transportation import TransportationReport
from trip_planner.models.specialist import Finding
from trip_planner.models.visa import VisaResearchReport
from trip_planner.services.response_synthesis import (
    SynthesisRequest, report_anchors, safe_request, synthesize_once, validate_response,
)
from scripts.benchmark_agent_tools import safe_metric
from scripts.routing_diagnostics import safe_routing


def request():
    return SynthesisRequest(
        latest_message="Which destination should we choose?",
        context={"origin": "Dubai", "duration_days": 5},
        recent_user_messages=["We enjoy nature and mountains."],
        grounded_draft="**Tbilisi, Georgia** — Mountain walks. [1]\n\nFlight duration remains unverified.",
        required_labels=["Tbilisi, Georgia"],
        required_text=["Flight duration remains unverified."],
        forbidden_labels=["Yerevan", "Armenia"],
    )


def raw(answer="**Tbilisi, Georgia** is my pick for its mountain walks. [1]\n\nFlight duration remains unverified.",
        question="Would you like to explore the mountain trips?"):
    return json.dumps({"answer":answer, "follow_up_question":question})


class StubLLM:
    def __init__(self, response=None, fail=False):
        self.messages = []
        self.response = response or raw()
        self.fail = fail

    def call(self, *, messages):
        self.messages.append(messages)
        if self.fail:
            raise RuntimeError("secret provider error; never record this")
        return self.response

    def get_token_usage_summary(self):
        return {"total_tokens": 142, "prompt_tokens": 100, "completion_tokens": 42,
                "successful_requests": 1}


class SynthesisTests(unittest.TestCase):
    def test_one_tool_free_call_and_usage(self):
        llm = StubLLM()
        result, metric = synthesize_once(request(), lambda: llm)
        self.assertEqual(len(llm.messages), 1)
        self.assertEqual(metric["synthesis_status"], "applied")
        self.assertEqual(metric["synthesis_attempts"], 1)
        self.assertEqual(metric["token_usage"]["total_tokens"], 142)
        self.assertIn("Tbilisi, Georgia", result[0])
        self.assertIn("Would you like", result[1])
        data = json.loads(llm.messages[0][1]["content"])
        self.assertIn("grounded_draft", data)
        self.assertNotIn("sources", data)

    def test_bad_json_fallback_no_retry(self):
        llm = StubLLM(response="This is not JSON.")
        result, metric = synthesize_once(request(), lambda: llm)
        self.assertIsNone(result)
        self.assertEqual(len(llm.messages), 1)
        self.assertEqual(metric["synthesis_reason"], "invalid_json")
        self.assertEqual(metric["token_usage"]["total_tokens"], 142)

    def test_provider_failure_fallback_no_payload_leak(self):
        llm = StubLLM(fail=True)
        result, metric = synthesize_once(request(), lambda: llm)
        self.assertIsNone(result)
        self.assertEqual(metric["synthesis_reason"], "provider_error")
        self.assertNotIn("secret", str(metric))
        self.assertEqual(len(llm.messages), 1)

    def test_invented_citation_rejected(self):
        for citation in ("[2]", "[99]"):
            with self.subTest(citation=citation):
                with self.assertRaisesRegex(ValueError, "citation_mismatch"):
                    validate_response(raw(f"Tbilisi, Georgia is a fit. {citation} Flight duration remains unverified."), request())

    def test_new_numbers_rejected(self):
        with self.assertRaisesRegex(ValueError, "new_numeric_claim"):
            validate_response(raw("Tbilisi, Georgia: 3-hour flight. [1] Flight duration remains unverified."), request())

    def test_missing_uncertainty_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing_qualification"):
            validate_response(raw("Tbilisi, Georgia is a confirmed fit. [1]"), request())

    def test_other_destination_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected_alternative"):
            validate_response(raw("Tbilisi, Georgia or Yerevan. [1] Flight duration remains unverified."), request())

    def test_invented_links_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_presentation"):
            validate_response(raw("Tbilisi, Georgia [1]. Flight duration remains unverified. https://example.com"), request())

    def test_followup_optional_and_only_one(self):
        result = validate_response(raw(question="Where next? What dates?"), request())
        self.assertEqual(result[1], "")
        r = request()
        r.required_question = "When are you travelling?"
        self.assertEqual(validate_response(raw(), r)[1], "")
        self.assertEqual(validate_response(raw(question=""), request())[1], "")

    def test_label_order_preserved(self):
        r = request()
        r.required_labels = ["Tbilisi, Georgia", "Baku, Azerbaijan"]
        with self.assertRaisesRegex(ValueError, "missing_or_reordered_label"):
            validate_response(raw("Baku, Azerbaijan, then Tbilisi, Georgia. [1] Flight duration remains unverified."), r)

    def test_long_input_no_provider_call(self):
        r = request()
        r.grounded_draft = "A" * 25000
        llm = StubLLM()
        result, metric = synthesize_once(r, lambda: llm)
        self.assertIsNone(result)
        self.assertEqual(metric["synthesis_attempts"], 0)
        self.assertFalse(llm.messages)

    def test_link_in_draft_no_provider_call(self):
        r = request()
        r.grounded_draft += "\nhttps://example.com"
        llm = StubLLM()
        result, metric = synthesize_once(r, lambda: llm)
        self.assertIsNone(result)
        self.assertEqual(metric["synthesis_reason"], "draft_contains_link")
        self.assertFalse(llm.messages)

    def test_payload_does_not_include_assistant_or_report_history(self):
        state = ConversationState(context=TripContext(origin="Dubai"),
            history=[Message(role="user", text="We like mountains"),
                     Message(role="assistant", text="PRIVATE LIVE PAYLOAD")],
            reports={"transport": TransportationReport(findings=[
                Finding(title="Old result", detail="UNRELATED OLD REPORT")])})
        payload = safe_request(state, "Recommend one", "Mountains are plausible.").payload()
        self.assertIn("We like mountains", payload)
        self.assertNotIn("PRIVATE LIVE PAYLOAD", payload)
        self.assertNotIn("UNRELATED OLD REPORT", payload)

    def test_unknown_and_negative_hotel_amenities_protected(self):
        report = HotelResearchReport(hotels=[HotelOption(name="Example", location="Old Town",
            rationale="Central base", parking_available=False)])
        _, protected = report_anchors(report)
        self.assertIn("Parking: not indicated", protected)
        self.assertIn("Vegetarian breakfast: not verified", protected)

    def test_visa_conditions_protected(self):
        report = VisaResearchReport(findings=[Finding(title="Eligibility", detail="Only if the permit is valid.")],
                                    limitations=["Recheck official entry conditions."])
        _, protected = report_anchors(report)
        self.assertIn("Only if the permit is valid.", protected)
        self.assertIn("Recheck official entry conditions.", protected)

    def test_ui_metrics_keep_synthesis_outcome(self):
        raw_metric = {"stage":"chat_synthesis","synthesis_status":"fallback",
                      "synthesis_attempts":1,"synthesis_reason":"missing_qualification",
                      "token_usage":{"total_tokens":100}}
        self.assertEqual(safe_metric(raw_metric), raw_metric)
        self.assertEqual(safe_routing({"synthesis_status":"applied"}), {"synthesis_status":"applied"})


@unittest.skipUnless(importlib.util.find_spec("crewai"), "CrewAI not installed")
class FlowSynthesisTests(unittest.TestCase):
    def make_chat(self, *, retained=False, fail=False, live=False, incomplete=False):
        from trip_planner.flows.conversation import TripConversation
        from trip_planner.services.research import ResearchSession
        from types import SimpleNamespace

        class Runtime:
            def __init__(self):
                self.calls = 0
                self.requests = []

            def interpret(self, task_input):
                fields = dict(execution_type="specialist", actions=["discovery"],
                             intent_quote=task_input.message, context_extraction_required=False)
                if retained:
                    fields.update(retained_view="recommend_one", selected_candidate="Tbilisi, Georgia",
                                  compare_previous_candidates=True)
                return CombinedTurnDecision(**fields), {"stage":"understand_turn"}

            def research(self, action, task_input):
                self.calls += 1
                session = ResearchSession("chat_discovery", "test", ResearchBudget())
                if live:
                    session.live = SimpleNamespace(used=True, sources=[], display=lambda t: t+"\nPRIVATE LIVE RESULT")
                report = DiscoveryReport(candidates=[DiscoveryOption(city_or_region="Tbilisi", country="Georgia",
                                                                     rationale="Mountains")])
                metric = {"stage":"chat_discovery", "live_content_used":live}
                if incomplete:
                    metric["research_contract_status"] = "incomplete"
                return report, session, metric

            def synthesize(self, req):
                self.requests.append(req)
                if fail:
                    return None, {"stage":"chat_synthesis","synthesis_status":"fallback"}
                return (req.grounded_draft, "Would you like a mountain excursion?"), {
                    "stage":"chat_synthesis","synthesis_status":"applied",
                    "synthesis_attempts":1, "token_usage":{"total_tokens":50}}
        runtime = Runtime()
        chat = TripConversation(runtime, current_date=date(2026,12,29))
        chat.state.context = TripContext(origin="Dubai")
        if retained:
            chat.state.discoveries = [DiscoveryOption(city_or_region="Tbilisi",country="Georgia",rationale="Mountains"),
                DiscoveryOption(city_or_region="Yerevan",country="Armenia",rationale="Culture")]
        return chat, runtime

    def test_fresh_research_single_synthesis_call(self):
        chat, runtime = self.make_chat()
        result = chat.ask("Recommend destinations")
        self.assertEqual(runtime.calls, 1)
        self.assertEqual(len(runtime.requests), 1)
        self.assertEqual(result.routing["synthesis_status"], "applied")
        self.assertIn("mountain excursion?", result.reply)
        self.assertEqual(len(chat.state.discoveries), 1)

    def test_retained_choice_no_research_single_synthesis(self):
        chat, runtime = self.make_chat(retained=True)
        result = chat.ask("Which is best?")
        self.assertEqual(runtime.calls, 0)
        self.assertEqual(len(runtime.requests), 1)
        self.assertTrue(result.routing["research_reused"])
        self.assertNotIn("Yerevan", result.reply)
        self.assertEqual(len(chat.state.discoveries), 2)

    def test_fallback_still_preserves_report(self):
        chat, runtime = self.make_chat(fail=True)
        result = chat.ask("Recommend destinations")
        self.assertEqual(result.routing["synthesis_status"], "fallback")
        self.assertIn("Tbilisi", result.reply)
        self.assertEqual(len(chat.state.discoveries), 1)

    def test_greeting_never_synthesized(self):
        chat, runtime = self.make_chat()
        chat.ask("Hi")
        self.assertFalse(runtime.requests)

    def test_restricted_live_response_never_synthesized_or_retained(self):
        chat, runtime = self.make_chat(live=True)
        result = chat.ask("Recommend destinations")
        self.assertFalse(runtime.requests)
        self.assertIn("PRIVATE LIVE RESULT", result.reply)
        self.assertNotIn("PRIVATE LIVE RESULT", chat.state.history[-1].text)
        self.assertEqual(result.routing["synthesis_status"], "skipped")

    def test_incomplete_research_never_synthesized(self):
        chat, runtime = self.make_chat(incomplete=True)
        result = chat.ask("Recommend destinations")
        self.assertFalse(runtime.requests)
        self.assertEqual(result.routing["synthesis_status"], "skipped")


if __name__ == "__main__":
    unittest.main()