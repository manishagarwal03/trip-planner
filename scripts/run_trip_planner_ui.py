"""Launch the single-user, loopback-only conversational UI."""
import argparse

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--provider", choices=["openai","gemini"], default="gemini")
    parser.add_argument("--model", default=None)
    parser.add_argument("--router-provider", choices=["openai","gemini"], default="openai")
    parser.add_argument("--router-model", default=None)
    parser.add_argument("--max-iter", type=int, default=8)
    parser.add_argument("--maps-call-limit", type=int, choices=range(0,16), default=0)
    parser.add_argument("--flight-call-limit", type=int, choices=range(0,10), default=0)
    parser.add_argument("--confirm-no-model-training", action="store_true")
    parser.add_argument("--confirm-paid-flight-subscription", action="store_true")
    parser.add_argument("--record-session", action="store_true",
                        help="Save original test prompts and safe diagnostics locally; omit research replies")
    parser.add_argument("--confirm-research-retention", action="store_true",
                        help="Confirm permission to retain generated web-research answers/reports; never archives live Maps or flight results")
    args = parser.parse_args(argv)
    if args.confirm_research_retention and not args.record_session:
        parser.error("--confirm-research-retention requires --record-session")
    if not 1024 <= args.port <= 65535 or args.max_iter < 1:
        parser.error("Choose port 1024–65535 and a positive max-iter.")
    from trip_planner.services.live_research import LiveToolPolicy
    from trip_planner.services.direct_lookup import DirectLookupSession
    try:
        policy = LiveToolPolicy(maps=bool(args.maps_call_limit), flights=bool(args.flight_call_limit),
                               no_model_training_confirmed=args.confirm_no_model_training,
                               paid_flight_subscription_confirmed=args.confirm_paid_flight_subscription)
    except ValueError as exc:
        parser.error(str(exc))
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.ui.api import create_app
    import uvicorn
    runtime = ConversationRuntime(
        LLMOverrides(provider=args.provider, model=args.model, max_tokens=8192, temperature=0.2),
        router_overrides=LLMOverrides(provider=args.router_provider, model=args.router_model,
                                     max_tokens=4096, temperature=0),
        max_iter=args.max_iter, verbose=False)
    chat = TripConversation(runtime, live_policy=policy, direct_lookups=DirectLookupSession(
        flight_limit=args.flight_call_limit, maps_limit=args.maps_call_limit))
    models = {"Concierge": args.router_model or args.router_provider,
              "Specialists": args.model or args.provider}
    recorder = None
    if args.record_session:
        from trip_planner.ui.session_recording import SessionRecorder
        recorder = SessionRecorder("artifacts/ui_sessions", models,
                                   research_retention_confirmed=args.confirm_research_retention)
        print("Recording enabled for original test prompts only. Do not enter secrets, "
              "personal identifiers or copied provider results. Live/uncertain replies are omitted.")
    app = create_app(chat, port=args.port, models=models, recorder=recorder)
    print(f"Open http://127.0.0.1:{args.port} — local single-user planner")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
