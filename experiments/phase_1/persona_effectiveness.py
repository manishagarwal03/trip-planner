import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from experiments.phase_1.personas import PERSONAS

from trip_planner.crews.travel import create_travel_crew
from trip_planner.llm import LLMOverrides

from trip_planner.models import (
    Money,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
    TripRequest,
)


OUTPUT_DIRECTORY = Path("artifacts/experiments/personas")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare travel agent personas."
    )

    parser.add_argument(
        "--persona",
        choices=[*PERSONAS.keys(), "all"],
        default="all",
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default="openai",
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be greater than zero")

    return args


def create_trip_request():
    return TripRequest(
        origin="Dubai",
        duration_days=5,

        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),

        constraints=TripConstraints(
            max_flight_hours=4,
            direct_flights_only=True,

            total_budget=Money(
                amount=12000,
                currency="AED",
            ),

            excluded_countries=[
                "United Arab Emirates",
                "Oman",
                "Saudi Arabia",
                "Bahrain",
                "Qatar",
                "Kuwait",
            ],
        ),

        preferences=TripPreferences(
            travel_style="family",
            priority="travel_convenience",

            preferred_activities=[
                "nature",
                "mountains",
                "adventure",
                "family-friendly activities",
            ],

            dietary_preferences=[
                "vegetarian",
            ],

            direct_flights_preferred=True,
        ),

        unresolved_requirements=[
            "Travel dates",
            "Passport nationality",
        ],
    )

def serialize_usage(usage):
    if usage is None:
        return {}

    if hasattr(usage, "model_dump"):
        return usage.model_dump()

    return {"raw": str(usage)}


def execute_experiment(
    persona_name,
    request,
    args,
    run_number,
):

    identity = PERSONAS[persona_name]

    crew = create_travel_crew(
        identity=identity,

        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
        ),

        verbose=args.verbose,
        max_iter=5,
        planning_config=None,
    )

    agent = crew.agents[0]

    print("\n" + "=" * 70)
    print(f"PERSONA: {persona_name.upper()}")
    print(f"RUN: {run_number}")
    print("=" * 70)

    start = perf_counter()

    result = crew.kickoff(
        inputs={
            "trip_request": request.model_dump_json(
                indent=2
            )
        }
    )

    elapsed = perf_counter() - start

    usage = serialize_usage(
        getattr(result, "token_usage", None)
    )

    record = {
        "persona": persona_name,
        "run": run_number,
        "provider": args.provider,
        "model": getattr(agent.llm, "model", None),
        "temperature": args.temperature,
        "identity": identity.model_dump(),
        "identity_characters": sum(
            len(value)
            for value in identity.model_dump().values()
        ),
        "trip_request": request.model_dump(mode="json"),
        "elapsed_seconds": round(elapsed, 3),
        "token_usage": usage,
        "output": result.raw,
    }

    print(f"\nElapsed: {elapsed:.3f}s")
    print("\nToken usage:")
    print(json.dumps(usage, indent=2))

    print("\nOUTPUT")
    print("-" * 70)
    print(result.raw)

    return record


def save_record(record, directory):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / (
        f"{record['persona']}"
        f"_run_{record['run']:02d}.json"
    )

    path.write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", path)


def print_summary(records):
    print("\n" + "=" * 100)
    print("EXPERIMENT SUMMARY")
    print("=" * 100)

    print(
        f"{'Persona':<12}"
        f"{'Run':>5}"
        f"{'Chars':>10}"
        f"{'Prompt':>10}"
        f"{'Output':>10}"
        f"{'Total':>10}"
        f"{'Calls':>8}"
        f"{'Time(s)':>10}"
    )

    for record in records:
        usage = record["token_usage"]

        print(
            f"{record['persona']:<12}"
            f"{record['run']:>5}"
            f"{record['identity_characters']:>10}"
            f"{usage.get('prompt_tokens', 0):>10}"
            f"{usage.get('completion_tokens', 0):>10}"
            f"{usage.get('total_tokens', 0):>10}"
            f"{usage.get('successful_requests', 0):>8}"
            f"{record['elapsed_seconds']:>10.3f}"
        )


def main():
    args = parse_args()
    request = create_trip_request()

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    directory = OUTPUT_DIRECTORY / timestamp

    persona_names = (
        list(PERSONAS)
        if args.persona == "all"
        else [args.persona]
    )

    records = []

    for run_number in range(1, args.runs + 1):

        for persona_name in persona_names:

            record = execute_experiment(
                persona_name=persona_name,
                request=request,
                args=args,
                run_number=run_number,
            )

            save_record(record, directory)
            records.append(record)

    print_summary(records)


if __name__ == "__main__":
    main()