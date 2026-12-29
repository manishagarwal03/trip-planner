"""Offline recording and HTTP adapter regression tests."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from trip_planner.ui.session_recording import SessionRecorder, capture_state


def empty_snapshot():
    from trip_planner.models.conversation import ConversationState
    return capture_state(ConversationState(), {"calls": {}})


def result(reply="Hello", *, research=False, live=False):
    return {
        "reply": reply,
        "actions": ["hotel"] if research else [],
        "routing": {"execution_type": "specialist" if research else "direct_reply",
                    "specialist_live_lookup": live},
        "metrics": [
            {"stage": "understand_turn", "token_usage": {"total_tokens": 10}},
            *([{"stage": "chat_hotel", "tool_calls": {"search": 1},
                "agent_live_calls": {"places": 1} if live else {},
                "research_contract_status": "incomplete"}] if research else []),
            {"stage": "turn", "elapsed_seconds": 2},
        ],
        "budget": {"calls": {"places": 1} if live else {}},
        "pending": [],
        "context": {"destination": "DO_NOT_SERIALIZE_CONTEXT"},
    }


class RecorderTests(TestCase):
    def test_recording_and_rotation(self):
        with TemporaryDirectory() as tmp:
            recorder = SessionRecorder(tmp, {"Concierge": "test"})
            first = recorder.path
            recorder.record("Hi", 2, result=result(), before=empty_snapshot(), after=empty_snapshot())
            recorder.record("Hotels?", 3, result=result("RESTRICTED_WEB_RESULT", research=True))
            recorder.record("What about the last one?", 4,
                            result=result("DERIVED_PROVIDER_RESULT"))
            recorder.record("Try again", 1, error_type="RuntimeError")
            text = (first / "conversation.md").read_text()
            self.assertIn("Hello", text)
            self.assertIn("Hotels?", text)
            self.assertNotIn("RESTRICTED_WEB_RESULT", text)
            self.assertNotIn("DERIVED_PROVIDER_RESULT", text)
            data = [json.loads(row) for row in (first / "execution.jsonl").read_text().splitlines()]
            self.assertEqual([x["reply_recorded"] for x in data], [True, False, False, False])
            self.assertNotIn("DO_NOT_SERIALIZE_CONTEXT", str(data))
            summary = json.loads((first / "summary.json").read_text())
            self.assertEqual(summary["turns"], 4)
            self.assertEqual(summary["failed_turns"], 1)
            self.assertEqual(summary["research_incomplete_turns"], 1)
            self.assertEqual(summary["reported_token_usage"]["total_tokens"], 30)
            self.assertEqual(summary["elapsed_seconds"], 10)
            self.assertEqual(summary["research_tool_calls"], {"search": 1})
            recorder.start_trip()
            self.assertNotEqual(first, recorder.path)
            recorder.record("Hi again", 1, result=result("Good morning"), before=empty_snapshot(), after=empty_snapshot())
            self.assertIn("Good morning", (recorder.path / "conversation.md").read_text())
            self.assertEqual(json.loads((first / "summary.json").read_text())["turns"], 4)

    def test_direct_lookup_and_sensitive_text(self):
        with TemporaryDirectory() as tmp:
            recorder = SessionRecorder(tmp, {})
            r = result("SECRET_RESPONSE")
            r["routing"]["direct_lookup"] = "flights"
            recorder.record("api_key=MY_SECRET", 1, result=r)
            text = (recorder.path / "conversation.md").read_text()
            self.assertNotIn("MY_SECRET", text)
            self.assertNotIn("SECRET_RESPONSE", text)

    def test_missing_metrics_fail_closed(self):
        with TemporaryDirectory() as tmp:
            recorder = SessionRecorder(tmp, {})
            r = result("UNCLASSIFIED_REPLY")
            r["metrics"] = []
            recorder.record("Question", 1, result=r)
            self.assertNotIn("UNCLASSIFIED_REPLY", (recorder.path / "conversation.md").read_text())

    def test_unwritable_root_does_not_break_chat(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "file"
            root.write_text("not a directory")
            recorder = SessionRecorder(root, {})
            self.assertFalse(recorder.enabled)
            recorder.record("Hi", 1, result=result())


@skipUnless(find_spec("fastapi") and find_spec("httpx"), "Install UI dependencies")
class RecordingHTTPTests(TestCase):
    def test_success_failure_and_new_trip(self):
        from fastapi.testclient import TestClient
        from trip_planner.models.conversation import ConversationState, TurnResult
        from trip_planner.services.direct_lookup import DirectLookupSession
        from trip_planner.ui.api import create_app

        class Fake:
            state = ConversationState()
            direct_lookups = DirectLookupSession(flight_limit=1, maps_limit=2)

            def ask(self, message):
                if message == "fail":
                    raise RuntimeError("RAW_PROVIDER_EXCEPTION")
                self.direct_lookups.reserve("places")
                return TurnResult(reply="DISPLAY_ONLY", actions=["hotel"],
                                  routing={"execution_type": "specialist",
                                           "private_payload": "RAW_PROVIDER"},
                                  metrics=[{"stage": "chat_hotel", "live_content_used": True,
                                            "private_payload": "RAW_PROVIDER"},
                                           {"stage": "turn", "elapsed_seconds": 1}])

            def reset(self):
                self.state = ConversationState()

        with TemporaryDirectory() as tmp:
            recorder = SessionRecorder(tmp, {})
            first = recorder.path
            client = TestClient(create_app(Fake(), recorder=recorder),
                                base_url="http://127.0.0.1:8765")
            token = re.search(r'name="trip-session" content="([^"]+)"', client.get("/").text)[1]
            headers = {"x-trip-session": token}
            r = client.post("/api/chat", headers=headers, json={"message": "Find hotels"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["reply"], "DISPLAY_ONLY")
            self.assertEqual(client.post("/api/chat", headers=headers,
                                         json={"message": "fail"}).status_code, 502)
            for p in (p for p in first.rglob("*") if p.is_file()):
                for secret in ("DISPLAY_ONLY", "RAW_PROVIDER"):
                    self.assertNotIn(secret, p.read_text())
            reset = client.post("/api/reset", headers=headers, json={})
            self.assertEqual(reset.status_code, 200)
            self.assertEqual(reset.json()["budget"]["calls"]["places"], 1)
            self.assertNotEqual(first, recorder.path)
            self.assertEqual(json.loads((first / "summary.json").read_text())["turns"], 2)


class SnapshotTests(TestCase):
    def test_full_generated_report_and_state_then_live_omission(self):
        from trip_planner.models.conversation import ConversationState
        from trip_planner.models.hotel import HotelResearchReport, HotelOption
        from trip_planner.models.visa import VisaResearchReport, EntryRequirement
        from trip_planner.models.research import ResearchEvidence

        state = ConversationState()
        state.context.origin = "Dubai"
        state.reports["hotel"] = HotelResearchReport(hotels=[
            HotelOption(name="Fixture hotel", location="Tbilisi", rationale="Generated reason")])
        state.reports["visa"] = VisaResearchReport(entry_requirements=[
            EntryRequirement(destination_country="Georgia", passport_nationality="India",
                             rule_quotes=["RAW_VERBATIM_SOURCE"])])
        state.evidence = [ResearchEvidence(evidence_id="E1", stage="test", scope="test",
            kind="search", provider="tavily", retrieved_at="today",
            url="https://example.com/private", title="RAW_EVIDENCE_TITLE")]
        before = capture_state(state, {"calls": {}}, include_content=True)
        state.context.destination = "Tbilisi"
        after = capture_state(state, {"calls": {}}, include_content=True)
        with TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp, {}, research_retention_confirmed=True)
            rec.record("Suggest hotels", 1, result=result("Generated hotel answer", research=True),
                       before=before, after=after)
            rows = rec.path / "turns"
            turn = json.loads((rows / "turn_0001.json").read_text())
            self.assertIsNone(turn["state_before"]["context"]["destination"])
            self.assertEqual(turn["state_after"]["context"]["destination"], "Tbilisi")
            self.assertEqual(turn["state_after"]["reports"]["hotel"]["generated_content"]
                             ["hotels"][0]["name"], "Fixture hotel")
            self.assertEqual(turn["reply"], "Generated hotel answer")
            self.assertNotIn("RAW_VERBATIM_SOURCE", str(turn))
            self.assertNotIn("RAW_EVIDENCE_TITLE", str(turn))
            live_after = capture_state(state, {"calls": {"places": 1}}, include_content=True)
            rec.record("Live lookup", 2, result=result("LIVE_REPLY", research=True, live=True),
                       before=after, after=live_after)
            turn = json.loads((rows / "turn_0002.json").read_text())
            self.assertIsNone(turn["reply"])
            self.assertNotIn("generated_content", str(turn))
            self.assertNotIn("LIVE_REPLY", str(turn))
            self.assertEqual(turn["state_after"]["reports"]["hotel"]["list_counts"]["hotels"], 1)
            rec.record("Follow-up", 1, result=result("DERIVED_REPLY"),
                       before=live_after, after=live_after)
            turn = json.loads((rows / "turn_0003.json").read_text())
            self.assertIsNone(turn["reply"])
            self.assertEqual(turn["state_after"]["context"]["destination"], "Tbilisi")

    def test_default_metadata_and_failed_state(self):
        from trip_planner.models.conversation import ConversationState
        from trip_planner.models.hotel import HotelResearchReport, HotelOption
        state = ConversationState()
        state.reports["hotel"] = HotelResearchReport(hotels=[
            HotelOption(name="PRIVATE_HOTEL", location="Tbilisi", rationale="Reason")])
        snapshot = capture_state(state, {"calls": {}}, include_content=True)
        with TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp, {})
            rec.record("Hotels", 1, result=result("PRIVATE_REPLY", research=True),
                       before=snapshot, after=snapshot)
            turn = json.loads((rec.path / "turns" / "turn_0001.json").read_text())
            self.assertNotIn("PRIVATE_HOTEL", str(turn))
            self.assertNotIn("PRIVATE_REPLY", str(turn))
            rec.record("Retry", 1, error_type="RuntimeError", before=snapshot, after=snapshot)
            turn = json.loads((rec.path / "turns" / "turn_0002.json").read_text())
            self.assertEqual(turn["status"], "failed")
            self.assertFalse(turn["metrics_available"])
            self.assertEqual(turn["state_after"]["reports"]["hotel"]["list_counts"]["hotels"], 1)


@skipUnless(find_spec("fastapi") and find_spec("httpx"), "Install UI dependencies")
class FullSnapshotHTTPTests(TestCase):
    def test_before_after_and_generated_report_from_http(self):
        from fastapi.testclient import TestClient
        from trip_planner.models.conversation import ConversationState, TurnResult
        from trip_planner.models.hotel import HotelResearchReport, HotelOption
        from trip_planner.services.direct_lookup import DirectLookupSession
        from trip_planner.ui.api import create_app

        class Fake:
            state = ConversationState()
            direct_lookups = DirectLookupSession(flight_limit=1, maps_limit=2)

            def ask(self, message):
                self.state.context.destination = "Tbilisi"
                self.state.reports["hotel"] = HotelResearchReport(hotels=[
                    HotelOption(name="Test hotel", location="Tbilisi", rationale="Test")])
                return TurnResult(reply="Generated response", actions=["hotel"],
                                  routing={"execution_type": "specialist", "applied_fields": ["destination"]},
                                  metrics=[{"stage": "chat_hotel", "tool_calls": {"search": 1}},
                                           {"stage": "turn", "elapsed_seconds": 1}])

        with TemporaryDirectory() as tmp:
            recorder = SessionRecorder(tmp, {}, research_retention_confirmed=True)
            client = TestClient(create_app(Fake(), recorder=recorder),
                                base_url="http://127.0.0.1:8765")
            token = re.search(r'name="trip-session" content="([^"]+)"', client.get("/").text)[1]
            response = client.post("/api/chat", headers={"x-trip-session": token},
                                   json={"message": "Hotels in Tbilisi"})
            self.assertEqual(response.status_code, 200)
            row = json.loads((recorder.path / "turns" / "turn_0001.json").read_text())
            self.assertEqual(row["prompt"], "Hotels in Tbilisi")
            self.assertEqual(row["reply"], "Generated response")
            self.assertIsNone(row["state_before"]["context"]["destination"])
            self.assertEqual(row["state_after"]["context"]["destination"], "Tbilisi")
            self.assertEqual(row["state_after"]["reports"]["hotel"]["generated_content"]
                             ["hotels"][0]["name"], "Test hotel")
            self.assertEqual(row["metrics"][0]["tool_calls"]["search"], 1)