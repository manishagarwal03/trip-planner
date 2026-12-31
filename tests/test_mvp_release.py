"""Release regression and retired experiment flags: offline checks."""
import unittest
from copy import deepcopy

from scripts.compare_evaluations import DIMENSIONS, MATCH_FIELDS, compare
from scripts.run_evaluation import parse_args
from trip_planner.evaluation.runner import safe_metrics


def artifacts():
    fixture = dict.fromkeys(MATCH_FIELDS, "same")
    fixture.update(profile="web_only", judge_enabled=True, provider="gemini",
                   model="specialist", router_provider="openai", router_model="router",
                   completed=True, planned_turns=1, cases=["demo"])
    row = dict(case="demo", turn="one", status="pass", actions=["hotel"], health=[],
               checks=[dict(group="routing", target="actions", status="pass")],
               metrics=[dict(stage="chat_synthesis", synthesis_attempts=1,
                             synthesis_status="applied", elapsed_seconds=10,
                             token_usage={"total_tokens":100}),
                        dict(stage="understand_turn", structured_attempts=1,
                             elapsed_seconds=2, input_payload_chars=200,
                             instruction_chars=1000,
                             token_usage={"prompt_tokens":300,"total_tokens":350})],
               judge=dict(status="evaluated",
                          dimensions={d:{"verdict":"pass"} for d in DIMENSIONS},
                          criteria=[dict(index=0, dimension="constraints", critical=True, verdict="pass")]),
               elapsed_seconds=15)
    baseline = {**fixture, "turns":[row]}
    return baseline, deepcopy(baseline)


class ReleaseRegressionTests(unittest.TestCase):
    def test_retired_profiles_rejected(self):
        for flag, value in (("--prompt-profile","compact"),("--synthesis-profile","router")):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                parse_args(["--suite","regression","--dry-run",flag,value])
        args, _, cases, profile = parse_args(["--suite","regression","--dry-run"])
        self.assertEqual(profile, "web_only")
        self.assertEqual(sum(len(case.turns) for case in cases), 21)

    def test_release_no_performance_requirement(self):
        a,b = artifacts()
        b["turns"][0]["elapsed_seconds"] = 20
        result = compare(a,b)
        self.assertEqual(result["experiment"], "release_regression")
        self.assertTrue(result["eligible_for_manual_review"])
        self.assertTrue(result["full_baseline_scope"])

    def test_release_block_new_downgrade_or_fallback(self):
        for change in ("quality","fallback","retry"):
            with self.subTest(change=change):
                a,b = artifacts()
                row = b["turns"][0]
                if change == "quality":
                    row["judge"]["dimensions"]["constraints"]["verdict"] = "partial"
                elif change == "fallback":
                    row["metrics"][0]["synthesis_status"] = "fallback"
                else:
                    row["metrics"][1]["structured_attempts"] = 2
                self.assertFalse(compare(a,b)["eligible_for_manual_review"])

    def test_release_requires_full_scope(self):
        a,b = artifacts()
        second = deepcopy(a["turns"][0])
        second["case"] = "another"
        a["turns"].append(second)
        a["cases"].append("another")
        a["planned_turns"] = 2
        with self.assertRaisesRegex(ValueError, "complete baseline scope"):
            compare(a,b)

    def test_unverified_is_disclosed_not_certified(self):
        a,b = artifacts()
        for artifact in (a,b):
            artifact["turns"][0]["judge"]["criteria"][0]["verdict"] = "unverified"
        r = compare(a,b)
        self.assertEqual(r["critical_criteria_not_passed"], 1)

    def test_historical_comparison_still_supported(self):
        a,b = artifacts()
        b.update(synthesis_profile="router", synthesis_provider="openai", synthesis_model="router")
        b["turns"][0]["metrics"][0]["elapsed_seconds"] = 5
        self.assertTrue(compare(a,b)["eligible_for_manual_review"])

    def test_diagnostic_allowlist_preserved(self):
        self.assertEqual(safe_metrics([{"stage":"chat_synthesis","synthesis_reason":"missing_qualification"}])[0]["synthesis_reason"], "missing_qualification")
        self.assertNotIn("synthesis_reason",safe_metrics([{"stage":"chat_synthesis","synthesis_reason":"private"}])[0])