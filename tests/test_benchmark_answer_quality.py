import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.benchmark_answer_quality import (
    DIMENSIONS, SCENARIOS, checkpoint, outcome_for, review_dimensions, run_case,
    select_cases, summarize, turn_issues,
)


class AnswerQualityBenchmarkTests(unittest.TestCase):
    def test_default_cases_and_maps(self):
        self.assertEqual(select_cases(None, False, False), ["international", "domestic", "visa"])
        self.assertEqual(select_cases(None, True, False), ["international", "domestic", "visa", "planning"])
        with self.assertRaises(ValueError):
            select_cases(["planning"], False, False)

    def test_flight_isolated(self):
        self.assertEqual(select_cases(["flight"], False, True), ["flight"])
        for cases, enabled in [(["flight"], False), (["visa", "flight"], True), (None, True)]:
            with self.assertRaises(ValueError):
                select_cases(cases, False, enabled)

    def test_fixture_valid(self):
        data = json.loads(SCENARIOS.read_text())
        self.assertEqual(len(data["international"]), 2)
        self.assertEqual(len(data["domestic"]), 2)
        self.assertEqual(len(data["planning"]), 4)
        self.assertEqual(len(data["visa"]), 2)
        ids = [turn["id"] for turns in data.values() for turn in turns]
        self.assertEqual(len(ids), len(set(ids)))

    def test_call_attempt_is_not_evidence(self):
        self.assertEqual(outcome_for([{"agent_live_calls": {"route": 1}}], "route"), "not_observed")
        self.assertEqual(outcome_for([{"live_tool_events": [{"tool": "route", "outcome": "failed"}]}], "route"), "failed")
        self.assertEqual(outcome_for([{"research_requirements": {"route": "ok"}}], "route"), "ok")
        self.assertEqual(outcome_for([{"stage": "direct_route", "status": "ok"}], "route"), "ok")

    def test_execution_flags_not_quality_score(self):
        turn = {"actions": ["hotel"], "tools": ["places"]}
        self.assertEqual(turn_issues(turn, ["hotel"], {}, [
            {"research_requirements": {"places": "ok"}}
        ]), [])
        self.assertIn("required_tool_not_verified:places", turn_issues(turn, ["hotel"], {}, []))
        self.assertIn("unexpected_actions", turn_issues(turn, [], {}, []))
        self.assertIn("unexpected_direct_lookup", turn_issues(turn, ["hotel"], {"direct_lookup": "places"}, []))

    def test_review_is_explicit_and_can_be_unverified(self):
        answers = iter(["bad", "p", "u", "f", "", "n", "p"])
        with contextlib.redirect_stdout(io.StringIO()):
            ratings = review_dimensions({"checks": ["Check"]}, read=lambda _: next(answers))
        self.assertEqual(ratings["correctness"], "pass")
        self.assertEqual(ratings["faithfulness"], "unverified")
        self.assertEqual(ratings["constraints"], "fail")
        self.assertEqual(ratings["relevance"], "pending")

    def test_only_review_labels_and_diagnostics_saved(self):
        turns = [{"id": "one", "message": "synthetic prompt", "checks": [], "actions": ["hotel"], "tools": []}]
        result = SimpleNamespace(actions=[SimpleNamespace(value="hotel")], routing={"private": "RAW_ROUTING"},
                                 metrics=[{"stage": "hotel", "token_usage": {"total_tokens": 100}, "raw": "RAW_SOURCE"}],
                                 reply="RESTRICTED_PROVIDER_REPLY")
        chat = SimpleNamespace(ask=lambda _: result)
        rows = []
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(directory) / "run.json"
            save = lambda: checkpoint(path, {}, rows, {}, False)
            run_case(chat, "planning", turns, rows, save,
                     lambda m: {"stage": m["stage"], "token_usage": m["token_usage"]},
                     lambda r: {}, review=True, read=lambda _: "u")
            raw = path.read_text()
            for forbidden in ("RESTRICTED_PROVIDER_REPLY", "RAW_ROUTING", "RAW_SOURCE"):
                self.assertNotIn(forbidden, raw)
            self.assertIn("RESTRICTED_PROVIDER_REPLY", out.getvalue())
            self.assertEqual(json.loads(raw)["summary"]["manual_ratings"]["unverified"], 6)
            self.assertEqual(json.loads(raw)["summary"]["reviewed_turns"], 1)

    def test_failed_turn_checkpoint_does_not_save_exception_text(self):
        def fail(_):
            raise RuntimeError("secret provider payload")
        rows, checkpoints = [], []
        turns = [{"id": "one", "message": "synthetic", "checks": [], "actions": [], "tools": []}]
        with contextlib.redirect_stdout(io.StringIO()):
            run_case(SimpleNamespace(ask=fail), "visa", turns, rows,
                     lambda: checkpoints.append(len(rows)), lambda m: m, lambda r: r)
        self.assertEqual(rows[0]["issues"], ["turn_exception:RuntimeError"])
        self.assertNotIn("secret", json.dumps(rows))
        self.assertEqual(checkpoints, [1])
        self.assertEqual(summarize(rows, {})["manual_ratings"]["pending"], len(DIMENSIONS))


if __name__ == "__main__":
    unittest.main()