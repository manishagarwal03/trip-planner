import argparse
import json

from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter

from experiments.phase_1.personas import PERSONAS

from experiments.phase_1.persona_effectiveness import (
    create_trip_request,
    serialize_usage,
)

from trip_planner.crews.travel import create_travel_crew
from trip_planner.llm import LLMOverrides

from trip_planner.tasks.destination_discovery import (
    create_destination_discovery_task,
)

OUTPUT_DIRECTORY = Path(
    "artifacts/experiments/candidate_discovery"
)

def positive_int(value: str) -> int:
    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero"
        )

    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate destination discovery with "
            "different candidate pool sizes."
        )
    )

    parser.add_argument(
        "--persona",
        choices=list(PERSONAS),
        default="detailed",
    )

    parser.add_argument(
        "--candidate-counts",
        nargs="+",
        type=positive_int,
        default=[3, 5, 10],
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
        type=positive_int,
        default=1,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )
    
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=None,
    )

    return parser.parse_args()


def execute_experiment(
    candidate_count,
    request,
    args,
    run_number,
):
    identity = PERSONAS[args.persona]
    task_factory = partial(
        create_destination_discovery_task,
        max_candidates=candidate_count,
    )

    crew = create_travel_crew(
        identity=identity,

        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        ),

        verbose=args.verbose,
        max_iter=5,
        planning_config=None,
        task_factory=task_factory,
    )

    agent = crew.agents[0]
    task = crew.tasks[0]

    # Capture templates before input interpolation.
    task_description = task.description
    expected_output = task.expected_output

    print("\n" + "=" * 80)
    print("DESTINATION DISCOVERY EXPERIMENT")
    print("=" * 80)

    print("Persona:", args.persona)
    print("Candidate limit:", candidate_count)
    print("Run:", run_number)
    print("Provider:", args.provider)
    print("Model:", getattr(agent.llm, "model", None))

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
        "experiment": "candidate_discovery",

        "persona": args.persona,
        "max_candidates": candidate_count,
        "run": run_number,
        "max_tokens_override": args.max_tokens,

        "provider": args.provider,
        "model": getattr(agent.llm, "model", None),
        "temperature": args.temperature,

        "identity": identity.model_dump(),

        "task_description": task_description,
        "expected_output": expected_output,

        "task_description_characters": len(
            task_description
        ),

        "trip_request": request.model_dump(
            mode="json"
        ),

        "execution_config": {
            "planning_enabled": False,
            "memory_enabled": False,
            "cache_enabled": False,
            "max_iter": 5,
        },

        "elapsed_seconds": round(elapsed, 3),
        "token_usage": usage,
        "output": result.raw,
    }

    print(f"\nElapsed: {elapsed:.3f}s")

    print("\nToken usage:")
    print(
        json.dumps(
            usage,
            indent=2,
            default=str,
        )
    )

    print("\nOUTPUT")
    print("-" * 80)
    print(result.raw)

    return record


def save_record(record, directory):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"{record['persona']}_"
        f"candidates_{record['max_candidates']:02d}_"
        f"run_{record['run']:02d}.json"
    )

    path = directory / filename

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
    print("CANDIDATE DISCOVERY EXPERIMENT SUMMARY")
    print("=" * 100)

    print(
        f"{'Persona':<12}"
        f"{'Limit':>8}"
        f"{'Run':>6}"
        f"{'Prompt':>10}"
        f"{'Output':>10}"
        f"{'Total':>10}"
        f"{'Calls':>8}"
        f"{'Time(s)':>10}"
    )

    print("-" * 100)

    for record in records:
        usage = record["token_usage"]

        print(
            f"{record['persona']:<12}"
            f"{record['max_candidates']:>8}"
            f"{record['run']:>6}"
            f"{usage.get('prompt_tokens', 0):>10}"
            f"{usage.get('completion_tokens', 0):>10}"
            f"{usage.get('total_tokens', 0):>10}"
            f"{usage.get('successful_requests', 0):>8}"
            f"{record['elapsed_seconds']:>10.3f}"
        )


def save_summary(records, directory):

    summary = [
        {
            "persona": record["persona"],
            "max_candidates": record["max_candidates"],
            "run": record["run"],
            "provider": record["provider"],
            "model": record["model"],
            "temperature": record["temperature"],
            "elapsed_seconds": record["elapsed_seconds"],
            "token_usage": record["token_usage"],
            "max_tokens_override": record["max_tokens_override"],
        }
        for record in records
    ]

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "summary.json"

    path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\nSummary saved:", path)


def main():

    args = parse_args()

    request = create_trip_request()

    # Remove duplicate limits while preserving order.
    candidate_counts = list(
        dict.fromkeys(args.candidate_counts)
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    directory = OUTPUT_DIRECTORY / timestamp

    print("=" * 80)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 80)

    print("Persona:", args.persona)
    print("Candidate limits:", candidate_counts)
    print("Provider:", args.provider)
    print("Temperature:", args.temperature)
    print("Runs:", args.runs)

    print(
        "Total executions:",
        len(candidate_counts) * args.runs,
    )

    print("\nTRIP REQUEST")
    print(request.model_dump_json(indent=2))

    records = []
    for run_number in range(1, args.runs + 1):
        for candidate_count in candidate_counts:

            record = execute_experiment(
                candidate_count=candidate_count,
                request=request,
                args=args,
                run_number=run_number,
            )

            save_record(
                record,
                directory,
            )

            records.append(record)

    print_summary(records)

    save_summary(
        records,
        directory,
    )


if __name__ == "__main__":
    main()