"""Offline schema/content tests; no models, network or paid tools."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pydantic import ValidationError
from trip_planner.evaluation.dataset import (
    DEFAULT_DATASET, EvaluationDataset, load_dataset, select_cases,
)

class EvaluationDatasetTests(TestCase):
    def setUp(self):
        self.dataset = load_dataset()
        self.raw = self.dataset.model_dump(mode="json")

    def test_v1_dataset_coverage(self):
        self.assertEqual(self.dataset.dataset_version, "1.0.0")
        self.assertEqual(len(self.dataset.cases), 14)
        self.assertEqual(sum(len(c.turns) for c in self.dataset.cases), 40)
        actions = {a for c in self.dataset.cases for t in c.turns
                   for options in t.expect.allowed_action_sets for a in options}
        self.assertTrue({"discovery", "transport", "hotel", "visa", "itinerary"} <= actions)
        self.assertEqual({c.suite for c in self.dataset.cases}, {"smoke", "regression", "challenge", "live"})

    def test_smoke_selection(self):
        cases = select_cases(self.dataset, suite="smoke")
        self.assertEqual(len(cases), 3)
        self.assertEqual(sum(len(c.turns) for c in cases), 7)
        self.assertTrue(all(c.profile == "web_only" for c in cases))

    def test_live_isolation(self):
        for case in self.dataset.cases:
            if case.profile != "live_flights":
                self.assertTrue(all("flights" not in t.expect.tools.required_attempts for t in case.turns))
        self.assertEqual([c.id for c in select_cases(self.dataset, case_ids=["live_flight"])], ["live_flight"])

    def test_unknown_case_and_empty_intersection(self):
        with self.assertRaises(ValueError):
            select_cases(self.dataset, case_ids=["not_a_case"])
        with self.assertRaises(ValueError):
            select_cases(self.dataset, suite="smoke", case_ids=["live_flight"])

    def test_duplicate_case_and_turn_ids(self):
        raw = deepcopy(self.raw)
        raw["cases"].append(deepcopy(raw["cases"][0]))
        with self.assertRaises(ValidationError):
            EvaluationDataset.model_validate(raw)
        raw = deepcopy(self.raw)
        raw["cases"][0]["turns"].append(deepcopy(raw["cases"][0]["turns"][0]))
        with self.assertRaises(ValidationError):
            EvaluationDataset.model_validate(raw)

    def test_required_live_tool_in_web_only_rejected(self):
        raw = deepcopy(self.raw)
        tools = raw["cases"][0]["turns"][0]["expect"]["tools"]
        tools["forbidden_attempts"] = []
        tools["required_attempts"] = ["flights"]
        with self.assertRaises(ValidationError):
            EvaluationDataset.model_validate(raw)

    def test_conflicting_tool_expectations_rejected(self):
        raw = deepcopy(self.raw)
        raw["cases"][0]["turns"][0]["expect"]["tools"]["required_attempts"] = ["search"]
        with self.assertRaises(ValidationError):
            EvaluationDataset.model_validate(raw)

    def test_invalid_context_operator_and_missing_eq_value(self):
        for check in [{"path": "origin", "op": "unknown", "value": "Dubai"},
                      {"path": "origin", "op": "eq"},
                      {"path": "origin", "op": "contains_all", "value": []}]:
            raw = deepcopy(self.raw)
            raw["cases"][0]["turns"][0]["expect"]["context_after"] = [check]
            with self.assertRaises(ValidationError):
                EvaluationDataset.model_validate(raw)

    def test_context_paths_exist_in_current_trip_model(self):
        from trip_planner.models.conversation import TripContext
        schema = TripContext.model_json_schema()
        def resolve_path(path):
            node = schema
            for part in path.split("."):
                if "$ref" in node:
                    node = schema["$defs"][node["$ref"].split("/")[-1]]
                if "anyOf" in node:
                    node = next(n for n in node["anyOf"] if n.get("type") != "null")
                    if "$ref" in node:
                        node = schema["$defs"][node["$ref"].split("/")[-1]]
                node = node["properties"][part]
        for case in self.dataset.cases:
            for turn in case.turns:
                for path in [c.path for c in turn.expect.context_after] + turn.expect.unchanged_paths:
                    with self.subTest(case=case.id, turn=turn.id, path=path):
                        resolve_path(path)

    def test_roundtrip_and_invalid_dataset(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"
            path.write_text(json.dumps(self.raw), encoding="utf-8")
            self.assertEqual(load_dataset(path), self.dataset)
            path.write_text('{"schema_version":2}', encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_dataset(path)