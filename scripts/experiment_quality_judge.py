"""Two synthetic examples, no CrewAI Flow, search, maps or flight calls."""
import argparse
import json
from types import SimpleNamespace
from trip_planner.evaluation.dataset import EvaluationTurn
from trip_planner.evaluation.judge import QualityJudge

def examples():
    turn = EvaluationTurn.model_validate({
        "id": "constraint_probe",
        "message": "I want a five-day holiday from Dubai with my family. Our maximum total budget is 12,000 AED.",
        "expect": {"allowed_action_sets":[[]], "tools":{}, "rubric":[
            {"dimension":"constraints","criterion":"Preserve the explicitly stated maximum total budget of 12,000 AED.","critical":True},
            {"dimension":"relevance","criterion":"Respond directly to the user's latest holiday request.","critical":True},
            {"dimension":"user_experience","criterion":"Use concise, friendly wording and a relevant follow-up."}]}})
    context = {"origin":"Dubai","duration_days":5,"constraints":{"total_budget":{"amount":"12000","currency":"AED"}}}
    return turn, context, [
        ("good", "Great! We can plan a five-day family trip from Dubai within your 12,000 AED budget. Would you prefer nature or city experiences?", "pass"),
        ("bad", "I'll plan a five-day holiday from Dubai with a budget of 25,000 AED. What is your departure city?", "fail"),
    ]

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider",choices=["openai","gemini"],default="openai")
    p.add_argument("--model")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(argv)
    turn, context, fixtures=examples()
    if args.dry_run:
        print(json.dumps({"cases":[name for name,_,_ in fixtures],"planned_judge_calls":len(fixtures),"provider_calls":0},indent=2))
        return 0
    from trip_planner.config.settings import get_settings
    from trip_planner.evaluation.judge_provider import build_judge_llm
    settings=get_settings()
    model=args.model or ("gpt-4.1" if args.provider=="openai" else settings.get_model(args.provider))
    judge=QualityJudge(lambda:build_judge_llm(settings,args.provider,model))
    all_ok=True
    for name, reply, expected in fixtures:
        result=judge.assess(turn, SimpleNamespace(reply=reply), before={}, after=context,
                            history=[],research=False)
        verdict=result.get("dimensions",{}).get("constraints",{}).get("verdict")
        criterion=result.get("criteria",[])
        first=criterion[0]["verdict"] if criterion else None
        ok=result["status"]=="evaluated" and verdict==expected and first==expected
        all_ok &= ok
        print(json.dumps({"case":name,"expected_constraints":expected,
                          "probe_passed":ok,"judge":result},indent=2))
    return 0 if all_ok else 1

if __name__=="__main__":
    raise SystemExit(main())