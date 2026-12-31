"""Offline judge contract, privacy and runner integration tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.run_evaluation import parse_args
from trip_planner.evaluation.dataset import load_dataset, select_cases, RubricCheck
from trip_planner.evaluation.judge import DIMENSIONS, QualityJudge, parse_judgement
from trip_planner.evaluation.runner import run_cases, write_checkpoint

BUDGET = {"calls": {}, "denied": {}, "maps_limit": 0, "flight_limit": 0}
TURN = {"stage": "turn", "elapsed_seconds": 0.01}
PASS = {"verdict":"pass", "reason":"meets_expectation"}

def output(n):
    return {"dimensions":{k:dict(PASS) for k in DIMENSIONS},
            "criteria":[{"index":i, **PASS} for i in range(n)]}

class FakeLLM:
    def __init__(self, calls, invalid=False):
        self.calls = calls
        self.invalid = invalid
    def call(self, messages):
        self.calls.append(messages)
        if self.invalid:
            return "PRIVATE_MODEL_OUTPUT"
        payload=json.loads(messages[1]["content"])
        return json.dumps(output(len(payload["rubric"])))
    def get_token_usage_summary(self):
        return {"total_tokens":25,"successful_requests":1,"secret":"PRIVATE_USAGE"}

class Context:
    def model_dump(self, **kwargs):
        return {"origin": "Dubai"}

class FakeChat:
    def __init__(self, taint=False):
        self.state = SimpleNamespace(context=Context())
        self.taint=taint
        self.turn=0
    def ask(self, message):
        self.turn+=1
        metrics=[{"stage":"understand_turn","token_usage":{"total_tokens":10}},TURN]
        if self.taint and self.turn==2:
            metrics.append({"stage":"direct_route","status":"ok","provider_attempts":1})
        return SimpleNamespace(actions=[],routing={},metrics=metrics,
            reply="PRIVATE_REPLY https://example.invalid/private",
            sources=[{"url":"PRIVATE_SOURCE","content":"PRIVATE_PROVIDER_CONTENT"}])

class JudgeTests(TestCase):
    def setUp(self):
        self.rubric=[RubricCheck(dimension="correctness",criterion="Use correct trip facts.",critical=True),
                     RubricCheck(dimension="faithfulness",criterion="Ground claims in sources.")]
    def test_research_is_not_certified(self):
        result=parse_judgement(json.dumps(output(2)),self.rubric,research=True)
        self.assertEqual(result["dimensions"]["correctness"]["verdict"],"unverified")
        self.assertEqual(result["dimensions"]["faithfulness"]["verdict"],"unverified")
        self.assertEqual(result["dimensions"]["relevance"]["verdict"],"pass")
        self.assertTrue(all(c["verdict"]=="unverified" for c in result["criteria"]))
    def test_known_correctness_failure_is_retained(self):
        raw=output(2)
        raw["dimensions"]["correctness"]={"verdict":"fail","reason":"incorrect_trip_fact"}
        self.assertEqual(parse_judgement(json.dumps(raw),self.rubric,research=True)
                         ["dimensions"]["correctness"]["verdict"],"fail")
    def test_bad_shape_extra_text_or_unknown_reason_rejected(self):
        raw=output(2)
        raw["criteria"][1]["index"]=0
        with self.assertRaises(ValueError):
            parse_judgement(json.dumps(raw),self.rubric,research=False)
        raw=output(2)
        raw["dimensions"]["relevance"]["reason"]="PRIVATE_MODEL_OUTPUT"
        with self.assertRaises(ValueError):
            parse_judgement(json.dumps(raw),self.rubric,research=False)
        raw=output(2)
        raw["extra"]="PRIVATE_MODEL_OUTPUT"
        with self.assertRaises(ValueError):
            parse_judgement(json.dumps(raw),self.rubric,research=False)
    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            parse_judgement('{"dimensions":{},"dimensions":{},"criteria":[]}',self.rubric,research=False)
    def test_no_live_judge_and_consent_required(self):
        with patch.dict("os.environ",{"CREWAI_TRACING_ENABLED":"false"}):
            with self.assertRaises(SystemExit):
                parse_args(["--judge"])
            with self.assertRaises(SystemExit):
                parse_args(["--judge","--case","live_flight","--live-flight",
                            "--confirm-no-model-training","--confirm-paid-flight-subscription","--dry-run"])
            args,_,_,_=parse_args(["--judge","--dry-run"])
            self.assertTrue(args.judge)
    def execute(self, *, taint=False, invalid=False):
        cases=select_cases(load_dataset(),suite="smoke")[:2]
        calls=[]
        judge=QualityJudge(lambda:FakeLLM(calls,invalid))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"evaluation.json"
            def save(rows,complete,elapsed,budget):
                return write_checkpoint(path,{"planned_turns":5,"judge_enabled":True},rows,complete,elapsed,budget)
            result=run_cases(cases,lambda case:FakeChat(taint=taint and case.id==cases[0].id),
                             lambda:BUDGET,save,judge=judge)
            text=path.read_text()
        return result,calls,text
    def test_one_call_per_turn_history_and_separate_cost(self):
        result,calls,text=self.execute()
        self.assertEqual(len(calls),5)
        self.assertEqual(result["summary"]["reported_token_usage"]["total_tokens"],50)
        self.assertEqual(result["summary"]["quality_evaluation"]["reported_token_usage"]["total_tokens"],125)
        self.assertEqual(result["summary"]["quality_status"],"evaluated")
        self.assertEqual(len(json.loads(calls[1][1]["content"])["history"]),2)
        self.assertEqual(json.loads(calls[3][1]["content"])["history"],[])
        for secret in ("PRIVATE_REPLY","PRIVATE_SOURCE","PRIVATE_PROVIDER_CONTENT","PRIVATE_USAGE","example.invalid"):
            self.assertNotIn(secret,text)
        for secret in ("PRIVATE_SOURCE","PRIVATE_PROVIDER_CONTENT","example.invalid"):
            self.assertNotIn(secret,json.dumps(calls))
    def test_case_taint_prevents_future_judge_calls(self):
        result,calls,_=self.execute(taint=True)
        self.assertEqual(len(calls),3)
        self.assertEqual([r["quality_status"] for r in result["turns"]],
                         ["evaluated","skipped","skipped","evaluated","evaluated"])
        self.assertEqual(result["summary"]["quality_status"],"incomplete")
    def test_invalid_judge_output_no_product_abort(self):
        result,calls,text=self.execute(invalid=True)
        self.assertEqual(len(calls),5)
        self.assertEqual(result["summary"]["executed_turns"],5)
        self.assertEqual(result["summary"]["quality_evaluation"]["turn_status"],{"error":5})
        self.assertNotIn("PRIVATE_MODEL_OUTPUT",text)