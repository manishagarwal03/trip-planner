"""Interactive local CLI, no persistent storage."""
import argparse
import json

from trip_planner.flows.conversation import TripConversation
from trip_planner.llm import LLMOverrides
from trip_planner.services.conversation_runtime import ConversationRuntime
from trip_planner.services.direct_lookup import DirectLookupSession, HELP
from trip_planner.services.live_research import LiveToolPolicy


def main():
    parser = argparse.ArgumentParser(description="Conversational Trip Planner")
    parser.add_argument("--provider", choices=["openai", "gemini"], default="gemini")
    parser.add_argument("--model")
    parser.add_argument("--router-provider", choices=["openai", "gemini"])
    parser.add_argument("--router-model")
    parser.add_argument("--router-max-tokens", type=int, default=4096)
    parser.add_argument("--debug-routing", action="store_true",
                        help="Print routing decisions and changed field names (no raw context)")
    parser.add_argument("--log-inputs", action="store_true",
                        help="Echo user messages into the output log; avoid private identifiers")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-iter", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--flight-call-limit", type=int, choices=range(10), default=0,
                        help="Combined direct and specialist FlightAPI attempts per session; default disabled")
    parser.add_argument("--maps-call-limit", type=int, default=5)
    parser.add_argument("--agent-maps", action="store_true")
    parser.add_argument("--agent-flights", action="store_true")
    parser.add_argument("--confirm-no-model-training", action="store_true")
    parser.add_argument("--confirm-paid-flight-subscription", action="store_true")
    args = parser.parse_args()
    if args.max_iter < 1 or args.max_tokens < 1 or args.router_max_tokens < 1:
        parser.error("max-iter and max-tokens must be positive")
    try:
        policy = LiveToolPolicy(args.agent_maps, args.agent_flights,
                                args.confirm_no_model_training, args.confirm_paid_flight_subscription)
        lookups = DirectLookupSession(flight_limit=args.flight_call_limit, maps_limit=args.maps_call_limit)
        if args.agent_flights and not args.flight_call_limit:
            raise ValueError("--agent-flights requires a positive --flight-call-limit")
    except ValueError as exc:
        parser.error(str(exc))
    router_provider = args.router_provider or args.provider
    router_model = args.router_model or (args.model if router_provider == args.provider else None)
    router_overrides = LLMOverrides(provider=router_provider, model=router_model,
                                   max_tokens=args.router_max_tokens, temperature=0.0)
    runtime = ConversationRuntime(LLMOverrides(provider=args.provider, model=args.model,
                                              max_tokens=args.max_tokens, temperature=0.2),
                                  verbose=args.verbose, max_iter=args.max_iter,
                                  router_overrides=router_overrides)
    chat = TripConversation(runtime, direct_lookups=lookups, live_policy=policy)
    last = None
    print("Trip Planner: Tell me about the trip you're considering.")
    print("Commands: /state, /reports, /pending, /routing, /metrics, /lookup-help, /lookup-budget, /reset, /exit")
    if args.log_inputs:
        print("Input logging enabled. Do not enter credentials or private document identifiers.")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not message:
            continue
        if message == "/exit":
            break
        if message == "/reset":
            chat.reset()
            last = None
            print("Trip context cleared.")
            continue
        if message == "/lookup-help":
            print(HELP)
            continue
        if message == "/lookup-budget":
            print(json.dumps(chat.direct_lookups.metrics(), indent=2))
            continue
        if message == "/state":
            print(chat.state.context.model_dump_json(indent=2))
            continue
        if message == "/reports":
            print(json.dumps({
                "discoveries": [item.model_dump(mode="json") for item in chat.state.discoveries],
                "reports": {key: report.model_dump(mode="json")
                            for key, report in chat.state.reports.items()},
            }, indent=2))
            continue
        if message == "/pending":
            print(json.dumps([{"action": p.action.value, "field": p.required_field,
                               "question": p.question} for p in chat.state.pending_actions], indent=2))
            continue
        if message == "/routing":
            print(json.dumps(last.routing if last else {}, indent=2))
            continue
        if message == "/metrics":
            print(json.dumps(last.metrics if last else [], indent=2))
            continue
        try:
            if args.log_inputs:
                print(f"User message: {message}")
            last = chat.ask(message)
            if args.debug_routing:
                print("Routing:", json.dumps(last.routing, indent=2))
            print(f"\nTrip Planner: {last.reply}")
            print(f"\n[Turn: {last.metrics[-1]['elapsed_seconds']:.1f}s; "
                  f"capabilities: {', '.join(a.value for a in last.actions) or 'none'}]")
            if last.routing.get("direct_lookup") or last.routing.get("specialist_live_lookup"):
                # Keep only diagnostics, not the provider display text.
                last = last.model_copy(update={"reply": ""})
        except Exception as exc:
            print(f"Unable to complete this turn ({type(exc).__name__}). "
                  "Try again or use --verbose to diagnose.")


if __name__ == "__main__":
    main()