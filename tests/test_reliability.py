"""Test the evaluation harness itself, not a requirement that known bugs persist."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import check_conversation_reliability as probes
from trip_planner.evaluation.dataset import load_dataset, DEFAULT_DATASET
from trip_planner.evaluation.deterministic import lookup_path, MISSING
from trip_planner.models.conversation import TripContext

DATASET=Path(__file__).resolve().parents[1]/"experiments/evaluation/conversation_reliability_v1.json"

class ReliabilityHarnessTests(TestCase):
    def test_isolated_dataset(self):
        data=load_dataset(DATASET)
        self.assertEqual(len(data.cases),6)
        self.assertEqual(sum(len(c.turns) for c in data.cases),24)
        self.assertTrue(all(c.profile=="web_only" and c.suite=="regression" for c in data.cases))
        self.assertEqual(len(load_dataset(DEFAULT_DATASET).cases),14)
        tags={tag for c in data.cases for tag in c.tags}
        self.assertTrue({f"OBS-{i:02d}" for i in range(1,13)} <= tags)
        # Resolve schema paths against a complete typed fixture rather than
        # a null parent, exactly as the evaluation runner does.
        ctx=TripContext(travellers={"adults":2,"children_count":1,"children_ages":[9]},
            constraints={"total_budget":{"amount":"60000","currency":"INR"}}).model_dump(mode="json")
        for c in data.cases:
            for t in c.turns:
                for path in [check.path for check in t.expect.context_after]+t.expect.unchanged_paths:
                    self.assertIsNot(lookup_path(ctx,path),MISSING,(c.id,t.id,path))
                self.assertTrue({"places","route","matrix","flights"} <= set(t.expect.tools.forbidden_attempts))

    def test_baseline_does_not_hide_errors_or_promote_failures(self):
        for fake,expected in [({"pass":lambda:True},(0,0)),
                              ({"fail":lambda:False},(1,0)),
                              ({"error":lambda:1/0},(1,1))]:
            with patch.object(probes,"PROBES",fake):
                for argv,status in zip(([],["--baseline"]),expected):
                    buf=StringIO()
                    with redirect_stdout(buf):
                        self.assertEqual(probes.main(argv),status)
                    report=json.loads(buf.getvalue())
                    self.assertEqual(report["provider_calls"],0)
                    self.assertEqual(report["passed"],int("pass" in fake))
                    self.assertEqual(report["failed"],int("fail" in fake))
                    self.assertEqual(report["errors"],int("error" in fake))

    def test_actual_probes_run_without_harness_errors(self):
        report=probes.run_probes()
        self.assertEqual(report["errors"],0)
        self.assertEqual(report["passed"]+report["failed"],len(probes.PROBES))
        self.assertEqual(report["provider_calls"],0)
        # Positive and negative controls must remain true; the three red
        # cases are evaluated via the explicitly strict CLI, not hidden
        # as permanent xfails in the default unit suite.
        known_red={"drive_split_quote","drive_pending_digits","drive_pending_words"}
        self.assertTrue(all(r["status"]=="pass" for r in report["results"] if r["id"] not in known_red))