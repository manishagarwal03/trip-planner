import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

from scripts.benchmark_tool_integration import Turn, build_turns, run_suite
from trip_planner.models.conversation import Capability, ConversationState, TurnResult


class FakeChat:
    def __init__(self, *, mutate=False, direct_status="ok"):
        self.state = ConversationState()
        self.direct_lookups = SimpleNamespace(metrics=lambda: {"calls": {}})
        self.messages = []
        self.mutate = mutate
        self.direct_status = direct_status

    def ask(self, message):
        self.messages.append(message)
        if message.startswith("/places"):
            if self.mutate:
                self.state.context.destination = "PROVIDER_SECRET_FIXTURE"
            return TurnResult(
                reply="PROVIDER_SECRET_FIXTURE", actions=[Capability.HOTEL],
                routing={"direct_lookup": "places", "llm_bypassed": True, "raw": "PROVIDER_SECRET_FIXTURE"},
                metrics=[{"stage": "direct_places", "status": self.direct_status,
                          "provider_attempts": 1, "elapsed_seconds": 0.1,
                          "raw": "PROVIDER_SECRET_FIXTURE", "token_usage": {}}])
        return TurnResult(reply="Ordinary answer", actions=[Capability.DISCOVERY],
                          metrics=[{"stage": "chat_discovery", "elapsed_seconds": 0.2,
                                    "token_usage": {"total_tokens": 10, "successful_requests": 1},
                                    "tool_calls": {"search": 1}}])


class BenchmarkTests(unittest.TestCase):
    def test_default_and_opt_in_counts(self):
        messages = [str(i) for i in range(9)]
        self.assertEqual(len(build_turns(messages)), 9)
        all_turns = build_turns(messages, live_maps=True,
                                departure_date=date.today() + timedelta(days=20))
        self.assertEqual(len(all_turns), 13)
        self.assertEqual([t.lookup for t in all_turns[-4:]], ["places", "route", "matrix", "flights"])
        with self.assertRaises(ValueError):
            build_turns(messages, lookups_only=True)

    def test_artifact_excludes_direct_content(self):
        chat = FakeChat()
        spec = [Turn("Suggest destinations", ("discovery",)),
                Turn('/places "Hotels"', ("hotel",), "places")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.json"
            result = run_suite(chat, spec, path, {})
            raw = path.read_text()
        self.assertNotIn("PROVIDER_SECRET_FIXTURE", raw)
        self.assertEqual(json.loads(raw)["turns"][0]["reply"], "Ordinary answer")
        self.assertFalse(result["turns"][1]["reply_saved"])
        self.assertEqual(result["summary"]["llm_calls"], 1)
        self.assertEqual(result["summary"]["direct_provider_attempts"], 1)
        self.assertEqual(result["summary"]["failures"], 0)

    def test_detects_bad_routing_and_direct_error(self):
        chat = FakeChat(direct_status="error")
        spec = [Turn('/places "Hotels"', ("transport",), "places")]
        with tempfile.TemporaryDirectory() as folder:
            result = run_suite(chat, spec, Path(folder) / "a.json", {})
        self.assertIn("unexpected_actions", result["turns"][0]["issues"])
        self.assertIn("direct_lookup_failed", result["turns"][0]["issues"])
        self.assertEqual(result["summary"]["failures"], 1)

    def test_stops_if_direct_lookup_changes_state(self):
        chat = FakeChat(mutate=True)
        spec = [Turn('/places "Hotels"', ("hotel",), "places"),
                Turn("Suggest destinations", ("discovery",))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            result = run_suite(chat, spec, path, {})
            self.assertNotIn("PROVIDER_SECRET_FIXTURE", path.read_text())
        self.assertTrue(result["stopped_early"])
        self.assertEqual(len(chat.messages), 1)


if __name__ == "__main__":
    unittest.main()