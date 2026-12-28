"""Replay Phase 3.3E messages in one chat session; live lookups are opt-in."""
import argparse
from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
from time import perf_counter


@dataclass(frozen=True)
class Turn:
    message: str
    expected_actions: tuple[str, ...]
    lookup: str | None = None
    expected_pending: tuple[str, ...] | None = None
    via_concierge: bool = False


def build_turns(messages, *, lookups_only=False, live_maps=False,
                departure_date=None, return_date=None):
    """Preserve the original nine-turn baseline, append explicit live lookups."""
    expected = [
        (), (), (), ("discovery",), ("transport",), ("hotel",),
        (), ("visa",), ("itinerary",),
    ]
    if not lookups_only and len(messages) != len(expected):
        raise ValueError("Original benchmark sequence changed; update expected actions.")
    turns = [] if lookups_only else [
        Turn(message, actions, expected_pending=("visa",) if i == 6 else None)
        for i, (message, actions) in enumerate(zip(messages, expected))
    ]
    if live_maps:
        if lookups_only:
            items = [
                ('/places "Family-friendly hotels in Tbilisi, Georgia with parking and vegetarian breakfast"', "hotel", "places"),
                ('/route "Tbilisi, Georgia" "Stepantsminda, Georgia" --mode DRIVE', "transport", "route"),
                ('/matrix "Rike Park, Tbilisi, Georgia" "National Botanical Garden, Tbilisi, Georgia" "Liberty Square, Tbilisi, Georgia" --mode WALK', "itinerary", "matrix"),
            ]
        else:
            items = [
                ("Find family-friendly hotels in Tbilisi, Georgia with parking and vegetarian breakfast. Show the live place search results.", "hotel", "places"),
                ("What is the driving distance and travel time from Tbilisi, Georgia to Stepantsminda, Georgia?", "transport", "route"),
                ("Show a walking travel time matrix between Rike Park, Tbilisi, Georgia; National Botanical Garden, Tbilisi, Georgia; and Liberty Square, Tbilisi, Georgia.", "itinerary", "matrix"),
            ]
        turns.extend(Turn(text, (action,), lookup, via_concierge=not lookups_only)
                     for text, action, lookup in items)
    if departure_date is not None:
        if lookups_only:
            command = f"/flights DXB TBS {departure_date}"
            if return_date is not None:
                command += f" --return-date {return_date}"
            command += " --adults 2 --children 1 --nonstop-only --max-journey-minutes 240"
        else:
            command = f"Find live flights from DXB to TBS departing {departure_date}"
            command += f" returning {return_date}" if return_date else " one-way"
            command += " for 2 adults and 1 child, nonstop only, maximum 240 minutes each way. Show the fare options."
        turns.append(Turn(command, ("transport",), "flights", via_concierge=not lookups_only))
    if not turns:
        raise ValueError("Enable at least one lookup in lookups-only mode.")
    return turns


def _usage(stages, field):
    return sum((m.get("token_usage") or {}).get(field, 0) or 0 for m in stages)


def _direct_metrics(metrics):
    # Explicitly allow only numeric/categorical diagnostics, not provider text,
    # source URLs, prices, place names, or provider response payloads.
    keys = ("stage", "status", "elapsed_seconds", "provider_attempts",
            "flight_limit", "maps_limit", "matrix_elements",
            "matrix_element_limit", "estimated_flight_credits")
    output = []
    for metric in metrics:
        out = {key: metric[key] for key in keys if key in metric}
        out["token_usage"] = {k: v for k, v in (metric.get("token_usage") or {}).items()
                              if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for key in ("calls", "denied"):
            if key in metric:
                out[key] = {k: int(v) for k, v in metric[key].items()
                            if k in {"places", "route", "matrix", "flights"}}
        output.append(out)
    return output


def summarize(turns, elapsed, lookup_budget):
    stages = [m for t in turns for m in t.get("metrics", []) if m.get("stage") != "turn"]
    direct = [m for m in stages if m.get("stage", "").startswith("direct_")]
    ordinary = [m for m in stages if not m.get("stage", "").startswith("direct_")]
    tool_calls = {}
    for metric in ordinary:
        for kind, count in (metric.get("tool_calls") or {}).items():
            tool_calls[kind] = tool_calls.get(kind, 0) + count
    return {
        "elapsed_seconds": round(elapsed, 3),
        "turn_count": len(turns),
        "ordinary_turns": sum(t["kind"] == "conversation" for t in turns),
        "direct_turns": sum(t["kind"] == "direct" for t in turns),
        "failures": sum(bool(t.get("issues")) for t in turns),
        "total_tokens": _usage(stages, "total_tokens"),
        "prompt_tokens": _usage(stages, "prompt_tokens"),
        "completion_tokens": _usage(stages, "completion_tokens"),
        "reasoning_tokens": _usage(stages, "reasoning_tokens"),
        "llm_calls": _usage(stages, "successful_requests"),
        "router_seconds": round(sum(m.get("elapsed_seconds", 0) for m in ordinary
                                    if m.get("stage") == "understand_turn"), 3),
        "router_tokens": _usage([m for m in ordinary if m.get("stage") == "understand_turn"], "total_tokens"),
        "ordinary_tool_calls": tool_calls,
        "direct_seconds": round(sum(m.get("elapsed_seconds", 0) for m in direct), 3),
        "direct_provider_attempts": sum(m.get("provider_attempts", 0) for m in direct),
        "direct_statuses": {m["stage"]: m.get("status") for m in direct},
        "lookup_budget": lookup_budget,
    }


def run_suite(chat, turns, path, config, *, show_replies=False):
    """Write an incrementally updated artifact, omitting live lookup output."""
    started = perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"config": config, "turns": []}
    for i, spec in enumerate(turns, 1):
        turn_started = perf_counter()
        turn = {"message": spec.message, "kind": "direct" if spec.lookup else "conversation",
                "expected_actions": list(spec.expected_actions), "issues": []}
        stop = False
        before = chat.state.model_dump(mode="json") if spec.lookup else None
        # Preserve comparability with the original nine specialist turns.
        # Then turn on the Concierge's direct tool route for the appended tests.
        chat.enable_concierge_tools = spec.via_concierge
        try:
            result = chat.ask(spec.message)
            actions = [a.value for a in result.actions]
            direct = bool(spec.lookup or result.routing.get("direct_lookup"))
            turn["actions"] = actions
            if direct:
                turn["reply_saved"] = False
                turn["metrics"] = _direct_metrics(result.metrics)
                turn["routing"] = {k: result.routing[k] for k in ("direct_lookup", "llm_bypassed", "response_mode_applied", "response_mode_requested") if k in result.routing}
                metrics = [m for m in turn["metrics"] if m.get("stage", "").startswith("direct_")]
                if (not spec.lookup or turn["routing"].get("direct_lookup") != spec.lookup
                        or turn["routing"].get("llm_bypassed") is not (not spec.via_concierge)):
                    turn["issues"].append("unexpected_direct_routing")
                if len(metrics) != 1 or metrics[0].get("provider_attempts") != 1:
                    turn["issues"].append("expected_one_provider_attempt")
                if spec.via_concierge:
                    if [m.get("stage") for m in turn["metrics"]
                        if m.get("stage") == "understand_turn"] != ["understand_turn"]:
                        turn["issues"].append("expected_concierge_call")
                    if any(m.get("stage", "").startswith("chat_") for m in turn["metrics"]):
                        turn["issues"].append("unexpected_specialist_call")
                    if _usage(metrics, "successful_requests") or _usage(metrics, "total_tokens"):
                        turn["issues"].append("unexpected_lookup_llm_usage")
                elif _usage(turn["metrics"], "successful_requests") or _usage(turn["metrics"], "total_tokens"):
                    turn["issues"].append("unexpected_llm_usage")
                if any(m.get("status") in {"error", "denied"} for m in metrics):
                    turn["issues"].append("direct_lookup_failed")
                if before is not None:
                    after = chat.state.model_dump(mode="json")
                    if spec.via_concierge and turn["routing"].get("direct_lookup"):
                        # Grounded user context updates/history are allowed;
                        # provider output must not create reports/evidence.
                        safe_history = (before.get("history", []) + [
                            {"role": "user", "text": spec.message},
                            {"role": "assistant", "text": "A live lookup was attempted; results are displayed separately and not retained."}
                        ])[-12:]
                        safe_reports = all(k in before["reports"] and v == before["reports"][k]
                                           for k, v in after["reports"].items())
                        safe_evidence = all(item in before["evidence"] for item in after["evidence"])
                        safe_discovery = all(item in before["discoveries"] for item in after["discoveries"])
                        unsafe = after["history"] != safe_history or not (safe_reports and safe_evidence and safe_discovery)
                    else:
                        unsafe = after != before
                    if unsafe:
                        turn["issues"].append("direct_lookup_changed_state")
                        stop = True
            else:
                turn["reply"] = result.reply
                turn["reply_saved"] = True
                turn["routing"] = result.routing
                turn["metrics"] = result.metrics
                turn["context"] = chat.state.context.model_dump(mode="json")
                turn["report_keys"] = list(chat.state.reports)
                turn["pending"] = [p.action.value for p in chat.state.pending_actions]
                if spec.expected_pending is not None and not set(spec.expected_pending) <= set(turn["pending"]):
                    turn["issues"].append("missing_expected_pending")
                if any(m.get("failed") for m in result.metrics):
                    turn["issues"].append("specialist_failed")
                if show_replies:
                    print(f"User: {spec.message}\nPlanner: {result.reply}")
            if set(actions) != set(spec.expected_actions):
                turn["issues"].append("unexpected_actions")
            del result
        except Exception as exc:
            turn["error_type"] = type(exc).__name__
            turn["issues"].append("exception")
            if spec.lookup and chat.state.model_dump(mode="json") != before:
                turn["issues"].append("direct_lookup_changed_state")
                stop = True
        turn["elapsed_seconds"] = round(perf_counter() - turn_started, 3)
        data["turns"].append(turn)
        data["summary"] = summarize(data["turns"], perf_counter() - started, chat.direct_lookups.metrics())
        data["stopped_early"] = stop
        # No final_state export: individual ordinary turn context is enough;
        # direct output should never appear in the saved transcript.
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        status = ", ".join(turn["issues"]) or "ok"
        print(f"{i}/{len(turns)} | {turn['kind']} | {turn['elapsed_seconds']:.3f}s | {turn.get('actions', [])} | {status}")
        if stop:
            break
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "gemini"], default="gemini")
    parser.add_argument("--model")
    parser.add_argument("--router-provider", choices=["openai", "gemini"])
    parser.add_argument("--router-model")
    parser.add_argument("--router-max-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-iter", type=int, default=6)
    parser.add_argument("--live-maps", action="store_true", help="Enable three explicit Maps requests (9 matrix elements)")
    parser.add_argument("--live-flight", action="store_true", help="Enable exactly one FlightAPI attempt (estimated 2 credits)")
    parser.add_argument("--departure-date", type=date.fromisoformat)
    parser.add_argument("--return-date", type=date.fromisoformat)
    parser.add_argument("--lookups-only", action="store_true", help="Skip the original nine LLM conversation turns")
    parser.add_argument("--show-replies", action="store_true", help="Print ordinary replies only; direct lookups show metrics")
    args = parser.parse_args()
    if min(args.router_max_tokens, args.max_tokens, args.max_iter) < 1:
        parser.error("Token and iteration limits must be positive.")
    if args.live_flight:
        if args.departure_date is None or args.departure_date <= date.today():
            parser.error("--live-flight requires a future --departure-date.")
        if args.return_date and args.return_date < args.departure_date:
            parser.error("Return date must not precede departure.")
    elif args.departure_date or args.return_date:
        parser.error("Flight dates require --live-flight.")
    if args.lookups_only and not (args.live_maps or args.live_flight):
        parser.error("Enable --live-maps or --live-flight with --lookups-only.")

    # Lazy imports mean the help/plan tests do not require CrewAI or API keys.
    from scripts.benchmark_conversation import MESSAGES
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.services.direct_lookup import DirectLookupSession

    router_provider = args.router_provider or args.provider
    router_model = args.router_model or (args.model if router_provider == args.provider else None)
    chat = TripConversation(ConversationRuntime(
        LLMOverrides(provider=args.provider, model=args.model, temperature=0.2, max_tokens=args.max_tokens),
        router_overrides=LLMOverrides(provider=router_provider, model=router_model,
                                     temperature=0.0, max_tokens=args.router_max_tokens),
        max_iter=args.max_iter),
        direct_lookups=DirectLookupSession(flight_limit=int(args.live_flight),
                                         maps_limit=3 if args.live_maps else 0,
                                         matrix_element_limit=9 if args.live_maps else 0))
    turns = build_turns(MESSAGES, lookups_only=args.lookups_only, live_maps=args.live_maps,
                        departure_date=args.departure_date, return_date=args.return_date)
    path = Path("artifacts/benchmarks") / f"phase3.3e-{router_provider}-{args.provider}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    config = {k: v.isoformat() if isinstance(v, date) else v for k, v in vars(args).items()}
    print(f"Running {len(turns)} turns; Maps opt-in={args.live_maps}; flight opt-in={args.live_flight}")
    data = run_suite(chat, turns, path, config, show_replies=args.show_replies)
    print(json.dumps(data["summary"], indent=2))
    print(f"Artifact: {path}")
    return 1 if data["summary"]["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())