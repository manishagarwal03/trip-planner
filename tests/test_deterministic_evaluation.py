"""Offline evaluator and execution contract tests."""
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json

from trip_planner.evaluation.dataset import load_dataset, select_cases, TurnExpectation
from trip_planner.evaluation.deterministic import evaluate_context, evaluate_turn, observe_tools
from trip_planner.evaluation.runner import run_cases, write_checkpoint, safe_metrics, summary
from scripts.run_evaluation import parse_args, validate_selection

BUDGET = {"calls":{}, "denied":{}, "maps_limit":0, "flight_limit":0}
TURN = {"stage":"turn","elapsed_seconds":0.01}
def expectation(actions=((),), context=(), unchanged=(), required=(), forbidden=()):
    return TurnExpectation.model_validate({"allowed_action_sets":[list(a) for a in actions],
        "context_after":list(context),"unchanged_paths":list(unchanged),
        "tools":{"required_attempts":list(required),"forbidden_attempts":list(forbidden)},
        "rubric":[{"dimension":"relevance","criterion":"Address the latest request."}]})

def evaluated(exp, actions=(), metrics=(TURN,), before=None, after=None,
              budget_before=BUDGET, budget_after=BUDGET, profile="web_only", routing=None):
    return evaluate_turn(exp, actions=actions, before=before or {}, after=after or {},
        metrics=list(metrics), routing=routing or {}, budget_before=budget_before,
        budget_after=budget_after, profile=profile)

def check(result, group, target):
    return next(c for c in result["checks"] if c["group"]==group and c["target"]==target)

class DeterministicTests(TestCase):
    def test_routes_are_exact_sets_and_alternatives(self):
        exp = expectation(actions=(("transport","hotel"), ()))
        self.assertEqual(evaluated(exp, ["hotel","transport"])["checks"][0]["status"], "pass")
        self.assertEqual(evaluated(exp, ["hotel"])["checks"][0]["status"], "fail")
        self.assertEqual(evaluated(exp)["checks"][0]["status"], "pass")

    def test_context_money_casefold_list_and_null(self):
        e = expectation(context=[
            {"path":"constraints.total_budget.amount","op":"eq","value":"12000"},
            {"path":"origin","op":"one_of","value":["Bengaluru","Bangalore"]},
            {"path":"places_of_interest","op":"contains_all","value":["Tbilisi","Kazbegi"]},
            {"path":"destination","op":"eq","value":None},
            {"path":"party_size","op":"not_null"}])
        checks = evaluate_context(e, {}, {"constraints":{"total_budget":{"amount":"12000.00"}},
            "origin":"bangalore","places_of_interest":["Kazbegi","Tbilisi"],"destination":None,"party_size":3})
        self.assertTrue(all(c["status"]=="pass" for c in checks))

    def test_missing_not_equal_null_and_unchanged(self):
        e=expectation(context=[{"path":"destination","op":"eq","value":None},
            {"path":"travellers.adults","op":"eq","value":2}], unchanged=["origin","duration_days"])
        checks=evaluate_context(e, {"origin":"Dubai","duration_days":5},
                                  {"travellers":None,"origin":"Dubai","duration_days":4})
        self.assertEqual([c["status"] for c in checks],["unverified","unverified","pass","fail"])

    def test_invalid_extraction_is_not_provider_attempt(self):
        e=expectation(actions=(("visa",),),required=["extract"])
        m={"stage":"chat_visa","tool_calls":{"extract":1},
           "web_tool_events":[{"tool":"extract","outcome":"invalid_arguments"}]}
        result=evaluated(e,["visa"],[m,TURN])
        self.assertEqual(check(result,"required_tool","extract")["status"],"fail")
        self.assertEqual(result["tools"]["extract"]["attempts"],0)

    def test_failed_attempt_passes_attempt_check_but_health_recorded(self):
        e=expectation(actions=(("hotel",),),required=["search"])
        m={"stage":"chat_hotel","tool_calls":{"search":1},
           "web_tool_events":[{"tool":"search","outcome":"failed"}],
           "research_contract_status":"incomplete"}
        r=evaluated(e,["hotel"],[m,TURN])
        self.assertEqual(check(r,"required_tool","search")["status"],"pass")
        self.assertIn("research_contract_incomplete",r["health"])
        self.assertIn("required_tool_no_ok:search",r["health"])
        self.assertEqual(r["quality_status"],"not_evaluated")

    def test_live_attempt_not_double_counted_and_web_profile_blocks(self):
        m={"stage":"chat_transport","tool_calls":{},"agent_live_calls":{"route":1},
           "live_tool_events":[{"tool":"route","outcome":"ok"}]}
        b={"calls":{"route":1}}
        e=expectation(actions=(("transport",),),required=["route"])
        r=evaluated(e,["transport"],[m,TURN],budget_after=b,profile="live_maps")
        self.assertEqual(r["tools"]["route"]["attempts"],1)
        self.assertEqual(check(r,"required_tool","route")["status"],"pass")
        r=evaluated(expectation(actions=(("transport",),)),["transport"],[m,TURN],budget_after=b)
        self.assertEqual(check(r,"forbidden_tool","route")["status"],"fail")

    def test_direct_matrix_and_denied(self):
        e=expectation(actions=(("itinerary",),),required=["matrix"])
        m={"stage":"direct_matrix","status":"ok","provider_attempts":1}
        r=evaluated(e,["itinerary"],[m,TURN],budget_after={"calls":{"matrix":1}},profile="live_maps")
        self.assertEqual(check(r,"required_tool","matrix")["status"],"pass")
        r=evaluated(e,["itinerary"],[{"stage":"direct_matrix","status":"denied","provider_attempts":0},TURN],profile="live_maps")
        self.assertEqual(check(r,"required_tool","matrix")["status"],"fail")

    def test_missing_telemetry_never_passes_absence(self):
        e=expectation(actions=(("hotel",),),forbidden=["search"])
        r=evaluated(e,["hotel"],[TURN])
        self.assertEqual(check(r,"forbidden_tool","search")["status"],"unverified")
        r=evaluated(expectation(actions=(("hotel",),),required=["search"]),["hotel"],
                    [{"stage":"chat_hotel","tool_calls":{"search":1}},TURN])
        self.assertEqual(check(r,"required_tool","search")["status"],"unverified")

    def test_no_research_greeting_and_retained_discovery(self):
        e=expectation(forbidden=["search"])
        self.assertEqual(evaluated(e)["status"],"pass")
        e=expectation(actions=(("discovery",),()),forbidden=["search"])
        r=evaluated(e,["discovery"],[{"stage":"chat_discovery","research_reused":True,"tool_calls":{}},TURN])
        self.assertEqual(r["status"],"pass")

    def test_missing_budget_visibility(self):
        r=evaluated(expectation(),budget_before={},budget_after={})
        self.assertEqual(check(r,"forbidden_tool","flights")["status"],"unverified")

    def test_sanitization_drops_strings_content_and_unknown_keys(self):
        m={"stage":"https://secret.invalid","token_usage":{"total_tokens":1,"sensitive":"RAW"},
           "scope":"SECRET","tool_calls":{"search":1,"RAW":9},"raw_content":"SECRET",
           "structured_errors":[{"text":"PRIVATE"}]}
        safe=json.dumps(safe_metrics([m]))
        for leak in ("secret.invalid","SECRET","PRIVATE","RAW"):
            self.assertNotIn(leak,safe)

class RunnerTests(TestCase):
    def test_runner_fresh_cases_checkpoints_and_no_content(self):
        cases=select_cases(load_dataset(),suite="smoke")[:2]
        created=[]; snapshots=[]
        class Context:
            def model_dump(self, **kwargs): return {"origin":None,"destination":None,"notes":["PRIVATE_SECRET"]}
        class Fake:
            def __init__(self): self.state=SimpleNamespace(context=Context())
            def ask(self, msg):
                return SimpleNamespace(actions=[],reply="PRIVATE_SECRET",sources=[{"url":"SECRET_URL"}],routing={},
                    metrics=[{"stage":"understand_turn","token_usage":{"total_tokens":7,"successful_requests":1}},TURN])
        def factory(case):
            chat=Fake();created.append(chat);return chat
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"evaluation.json"
            def save(rows, complete, elapsed, budget):
                snapshots.append((len(rows),complete))
                return write_checkpoint(path,{"planned_turns":5},rows,complete,elapsed,budget)
            result=run_cases(cases,factory,lambda:BUDGET,save)
            self.assertEqual(len(created),2)
            self.assertEqual(result["summary"]["executed_turns"],5)
            self.assertEqual(result["summary"]["reported_token_usage"]["total_tokens"],35)
            self.assertEqual(snapshots[0],(0,False))
            self.assertEqual(snapshots[-1],(5,True))
            self.assertNotIn("PRIVATE_SECRET",path.read_text())
            self.assertNotIn("SECRET_URL",path.read_text())

    def test_turn_exception_skips_only_remaining_case(self):
        cases=select_cases(load_dataset(),suite="smoke")[:2]
        class Context:
            def model_dump(self,**kwargs): return {}
        class Fake:
            state=SimpleNamespace(context=Context())
            def ask(self,msg): raise RuntimeError("DO_NOT_SAVE")
        def save(rows,complete,elapsed,budget):
            return {"rows":deepcopy(rows),"complete":complete}
        result=run_cases(cases,lambda case:Fake(),lambda:BUDGET,save)
        self.assertEqual([r["status"] for r in result["rows"]],
                         ["error","skipped","skipped","error","skipped"])
        self.assertNotIn("DO_NOT_SAVE",json.dumps(result))

    def test_summary_unverified_in_denominator(self):
        r={"status":"unverified","checks":[{"group":"routing","status":"pass"},{"group":"context_after","status":"unverified"}]}
        s=summary([r],1,0)
        self.assertEqual(s["deterministic_check_pass_rate_pct"],50)
        self.assertEqual(s["quality_status"],"not_evaluated")

class CliTests(TestCase):
    def test_default_smoke_and_explicit_live_block(self):
        with patch.dict("os.environ",{"CREWAI_TRACING_ENABLED":"false"}):
            _, _, cases, profile=parse_args(["--dry-run"])
            self.assertEqual(sum(len(c.turns) for c in cases),7)
            self.assertEqual(profile,"web_only")
            with self.assertRaises(SystemExit):
                parse_args(["--case","live_flight","--dry-run"])
            with self.assertRaises(SystemExit):
                parse_args(["--suite","live","--dry-run"])

    def test_stale_live_dates_rejected_with_explicit_flags(self):
        cases=select_cases(load_dataset(),case_ids=["live_flight"])
        args=SimpleNamespace(live_maps=False,live_flight=True,confirm_no_model_training=True,
                             confirm_paid_flight_subscription=True)
        with patch.dict("os.environ",{"CREWAI_TRACING_ENABLED":"false"}):
            self.assertEqual(validate_selection(cases,args,date(2026,12,29)),"live_flights")
            with self.assertRaises(ValueError):
                validate_selection(cases,args,date(2027,2,15))
