import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.benchmark_agent_tools import run, build_messages
from trip_planner.models.conversation import TurnResult


class AgentBenchmarkTests(unittest.TestCase):
    def test_no_raw_provider_content_in_artifact(self):
        class Chat:
            direct_lookups = SimpleNamespace(metrics=lambda: {"calls": {"route": 1}})
            def ask(self, message):
                return TurnResult(reply="PROVIDER_FIXTURE", actions=["transport"],
                    routing={"specialist_live_lookup": True, "raw": "PROVIDER_FIXTURE"},
                    metrics=[{"stage": "chat_transport", "agent_live_calls": {"route": 1},
                              "raw": "PROVIDER_FIXTURE"}])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bench.json"
            result = run(Chat(), [("comparison", "transport", ("route",))], path)
            self.assertEqual(result["failures"], 0)
            self.assertNotIn("PROVIDER_FIXTURE", path.read_text())

    def test_four_turns_and_opt_in_flight(self):
        self.assertEqual(len(build_messages()), 4)
        self.assertEqual(build_messages("2027-02-15", "2027-02-19")[-1][-1], ("flights",))


if __name__ == "__main__":
    unittest.main()
