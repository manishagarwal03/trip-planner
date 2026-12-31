"""Phase 4C.3 deterministic and optional model-based evaluation of the existing trip planner."""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from secrets import token_hex

from trip_planner.evaluation.dataset import DEFAULT_DATASET, load_dataset, select_cases
from trip_planner.evaluation.runner import run_cases, write_checkpoint

def validate_selection(cases, args, today):
    profiles = {c.profile for c in cases}
    if len(profiles) != 1:
        raise ValueError("Run one provider profile at a time; select individual live cases.")
    profile = next(iter(profiles))
    if profile == "web_only":
        if args.live_maps or args.live_flight:
            raise ValueError("Web-only cases cannot enable live lookups.")
    elif profile == "live_maps":
        if not args.live_maps or args.live_flight or not args.confirm_no_model_training:
            raise ValueError("Live Maps requires --live-maps --confirm-no-model-training.")
    else:
        if not args.live_flight or args.live_maps or not args.confirm_no_model_training or not args.confirm_paid_flight_subscription:
            raise ValueError("Live flights require --live-flight and both confirmation flags.")
        for case in cases:
            for turn in case.turns:
                if "flights" not in turn.expect.tools.required_attempts:
                    continue
                # The v1 flight fixture explicitly supplies calendar dates.
                # Fail closed for stale/unrecognized fixtures; don't swap dates.
                dates = re.findall(r"\b\d{1,2} [A-Za-z]+ \d{4}\b", turn.message)
                if len(dates) != 2:
                    raise ValueError("Live flight fixture requires two explicit future dates (day month year).")
                parsed = [datetime.strptime(d, "%d %B %Y").date() for d in dates]
                if parsed[0] <= today or parsed[1] < parsed[0]:
                    raise ValueError("Live flight fixture dates are stale or invalid. Version updated fixtures before running.")
    if os.getenv("CREWAI_TRACING_ENABLED", "").strip().lower() in {"true","1","yes","on"}:
        raise ValueError("Disable CrewAI tracing before evaluation.")
    return profile

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--suite", choices=["smoke","regression","challenge","live"])
    p.add_argument("--case", action="append")
    p.add_argument("--label", default="4c31")
    p.add_argument("--provider", choices=["openai","gemini"], default="gemini")
    p.add_argument("--model")
    p.add_argument("--router-provider", choices=["openai","gemini"], default="openai")
    p.add_argument("--router-model")
    p.add_argument("--max-iter", type=int, default=8, choices=range(1,16))
    p.add_argument("--live-maps", action="store_true")
    p.add_argument("--maps-call-limit", type=int, choices=range(1,16), default=4)
    p.add_argument("--live-flight", action="store_true")
    p.add_argument("--confirm-no-model-training", action="store_true")
    p.add_argument("--confirm-paid-flight-subscription", action="store_true")
    p.add_argument("--judge", action="store_true", help="Optional one-call-per-turn answer review (web-only).")
    p.add_argument("--judge-provider", choices=["openai","gemini"], default="openai")
    p.add_argument("--judge-model")
    p.add_argument("--confirm-judge-data-use", action="store_true",
                   help="Confirm synthetic conversations and generated replies may be sent to the judge provider under applicable data terms.")
    p.add_argument("--show-judge-review", action="store_true",
                   help="Print evaluated replies and ratings locally; never written to the artifact.")
    p.add_argument("--dry-run", action="store_true", help="Validate selection; no LLM or tools.")
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/evaluations"))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", args.label):
        p.error("Invalid label.")
    try:
        dataset = load_dataset(args.dataset)
        cases = select_cases(dataset, suite=args.suite or (None if args.case else "smoke"), case_ids=args.case)
        profile = validate_selection(cases, args, date.today())
        if args.judge and profile != "web_only":
            raise ValueError("Judge is limited to web-only evaluation; do not send live Maps/FlightAPI responses.")
        if args.judge and not args.confirm_judge_data_use and not args.dry_run:
            raise ValueError("Judge requires --confirm-judge-data-use for eligible synthetic conversations.")
        if args.show_judge_review and not args.judge:
            raise ValueError("--show-judge-review requires --judge.")
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return args, dataset, cases, profile

def main(argv=None):
    args, dataset, cases, profile = parse_args(argv)
    plan = {"dataset_version":dataset.dataset_version, "reference_date":str(dataset.reference_date),
            "dataset_sha256":hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "profile":profile, "cases":[c.id for c in cases],
            "planned_turns":sum(len(c.turns) for c in cases),
            "maps_limit":args.maps_call_limit if profile=="live_maps" else 0,
            "flight_limit":int(profile=="live_flights"), "matrix_element_limit":25}
    if args.judge:
        plan.update(judge_enabled=True, judge_transport="provider_schema_v1", judge_provider=args.judge_provider,
                    judge_model=args.judge_model or ("gpt-4.1" if args.judge_provider=="openai" else "configured_default"),
                    max_judge_attempts=plan["planned_turns"])
    if args.dry_run:
        print(json.dumps({**plan, "provider_calls":0},indent=2))
        return 0

    # Lazy import: dry-run and deterministic unit tests don't need CrewAI.
    from trip_planner.config.settings import get_settings
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.services.direct_lookup import DirectLookupSession
    from trip_planner.services.live_research import LiveToolPolicy

    settings = get_settings()
    model = args.model or settings.get_model(args.provider)
    router_model = args.router_model or ("gpt-4.1" if args.router_provider == "openai" else settings.get_model(args.router_provider))
    runtime = ConversationRuntime(
        LLMOverrides(provider=args.provider, model=model, max_tokens=8192, temperature=0.2),
        router_overrides=LLMOverrides(provider=args.router_provider, model=router_model, max_tokens=4096, temperature=0),
        max_iter=args.max_iter, verbose=False)
    policy = LiveToolPolicy(maps=profile=="live_maps", flights=profile=="live_flights",
        no_model_training_confirmed=args.confirm_no_model_training,
        paid_flight_subscription_confirmed=args.confirm_paid_flight_subscription)
    lookup = DirectLookupSession(maps_limit=plan["maps_limit"], flight_limit=plan["flight_limit"],
                                 matrix_element_limit=plan["matrix_element_limit"])
    judge = None
    if args.judge:
        from trip_planner.evaluation.judge import QualityJudge
        from trip_planner.evaluation.judge_provider import build_judge_llm
        judge_model = args.judge_model or ("gpt-4.1" if args.judge_provider=="openai" else settings.get_model(args.judge_provider))
        plan["judge_model"] = judge_model
        def review(message, reply, ratings):
            print("\n[Local judge review — not saved in artifact]", flush=True)
            print("User:", message)
            print("Assistant:", reply)
            print(json.dumps(ratings, indent=2), flush=True)
        judge = QualityJudge(lambda: build_judge_llm(settings, args.judge_provider, judge_model),
            review=review if args.show_judge_review else None)
    # Profile budget is shared across fresh case conversations, not reset per case.
    current_date = date.today()
    path = args.artifacts_dir / (f"{args.label}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{token_hex(3)}") / "evaluation.json"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=False)
    header = {**plan, "mode":"deterministic_and_judge_v1" if args.judge else "deterministic_v1","execution_date":str(current_date),
              "provider":args.provider,"model":model,"router_provider":args.router_provider,
              "router_model":router_model,"max_iter":args.max_iter,
              "content_policy":"Diagnostics only. No prompts, replies, context values, report content, URLs, evidence or tool payloads stored."}
    print(f"Evaluation artifact: {path}",flush=True)
    def save(rows, complete, elapsed, budget):
        return write_checkpoint(path, header, rows, complete, elapsed, budget)
    def progress(row):
        print(f"{row['case']}/{row['turn']}: {row['status']} ({row['elapsed_seconds']:.2f}s)",flush=True)
    try:
        artifact = run_cases(cases,
            lambda case: TripConversation(runtime, current_date=current_date, live_policy=policy, direct_lookups=lookup),
            lookup.metrics, save, progress=progress, judge=judge)
    except KeyboardInterrupt:
        print(f"Interrupted. Partial diagnostics saved: {path}")
        return 130
    print(json.dumps(artifact["summary"],indent=2))
    print(f"Artifact: {path}")
    summary = artifact["summary"]
    judge_complete = not args.judge or summary["quality_status"] == "evaluated"
    return 0 if summary["deterministic_gate_passed"] and judge_complete else 1

if __name__ == "__main__":
    raise SystemExit(main())