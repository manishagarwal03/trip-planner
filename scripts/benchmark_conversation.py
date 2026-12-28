"""Explicit live benchmark: one nine-turn conversation per invocation, saves JSON."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from trip_planner.flows.conversation import TripConversation
from trip_planner.llm import LLMOverrides
from trip_planner.services.conversation_runtime import ConversationRuntime

MESSAGES = [
    "Hi, how are you?",
    "I want to plan a five-day family vacation from Dubai.",
    "We are two adults and a nine-year-old child, with a budget of AED 12,000.",
    "Suggest three destinations within four hours of nonstop flight, excluding GCC countries.",
    "Georgia looks interesting. Can I drive to Kazbegi?",
    "Suggest three family-friendly hotels in Tbilisi with parking and vegetarian breakfast.",
    "Do we need a visa?",
    "We have Indian passports and UAE Golden Visas.",
    "Create a relaxed five-day itinerary.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "gemini"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--router-provider", choices=["openai", "gemini"])
    parser.add_argument("--router-model")
    parser.add_argument("--router-max-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-iter", type=int, default=6)
    args = parser.parse_args()
    router_provider = args.router_provider or args.provider
    router_model = args.router_model or (args.model if router_provider == args.provider else None)
    chat = TripConversation(ConversationRuntime(
        LLMOverrides(provider=args.provider, model=args.model, temperature=0.2, max_tokens=args.max_tokens),
        router_overrides=LLMOverrides(provider=router_provider, model=router_model,
                                     temperature=0.0, max_tokens=args.router_max_tokens),
        max_iter=args.max_iter))
    # Historical benchmark saves full replies: never enable direct provider lookups here.
    chat.enable_concierge_tools = False
    path = Path("artifacts/benchmarks") / f"v32-{router_provider}-{args.provider}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"config": vars(args), "router_provider": router_provider, "turns": []}
    started = perf_counter()
    for message in MESSAGES:
        turn_started = perf_counter()
        try:
            result = chat.ask(message)
            turn = {"message": message, **result.model_dump(mode="json"),
                    "context": chat.state.context.model_dump(mode="json"),
                    "report_keys": list(chat.state.reports),
                    "pending": [p.action.value for p in chat.state.pending_actions]}
        except Exception as exc:
            turn = {"message": message, "error_type": type(exc).__name__}
        turn["elapsed_seconds"] = round(perf_counter() - turn_started, 3)
        data["turns"].append(turn)
        stages = [m for t in data["turns"] for m in t.get("metrics", []) if m.get("stage") != "turn"]
        data["summary"] = {"elapsed_seconds": round(perf_counter() - started, 3),
                           "total_tokens": sum(m.get("token_usage", {}).get("total_tokens", 0) for m in stages),
                           "llm_calls": sum(m.get("token_usage", {}).get("successful_requests", 0) for m in stages),
                           "router_seconds": sum(m.get("elapsed_seconds", 0) for m in stages if m.get("stage") == "understand_turn"),
                           "router_tokens": sum(m.get("token_usage", {}).get("total_tokens", 0) for m in stages if m.get("stage") == "understand_turn"),
                           "failures": sum("error_type" in t or any(m.get("failed") for m in t.get("metrics", [])) for t in data["turns"])}
        data["final_state"] = chat.state.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(data['turns'])}/9: {turn['elapsed_seconds']}s | {turn.get('actions', turn.get('error_type'))}")
    print(json.dumps(data["summary"], indent=2))
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()