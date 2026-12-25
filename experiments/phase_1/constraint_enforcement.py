import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from experiments.phase_1.personas import PERSONAS

from experiments.phase_1.persona_effectiveness import (
    create_trip_request,
    serialize_usage,
)

from experiments.phase_1.task_variants import (
    TASK_VARIANTS,
)

from trip_planner.crews.travel import create_travel_crew
from trip_planner.llm import LLMOverrides


OUTPUT_DIRECTORY = Path(
    "artifacts/experiments/constraint_enforcement"
)


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline and strict constraint "
            "enforcement task instructions."
        )
    )

    parser.add_argument(
        "--persona",
        choices=[*PERSONAS.keys(), "all"],
        default="all",
    )

    parser.add_argument(
        "--task-variant",
        choices=[*TASK_VARIANTS.keys(), "all"],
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
        parser.error(
            "--runs must be greater than zero"
        )

    return args


def execute_experiment(
    persona_name,
    task_variant,
    request,
    args,
    run_number,
):

    identity = PERSONAS[persona_name]

    task_factory = TASK_VARIANTS[task_variant]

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
        task_factory=task_factory,
    )

    agent = crew.agents[0]
    task = crew.tasks[0]

    # Capture the original task before kickoff
    # interpolates the trip request.
    task_description = task.description
    expected_output = task.expected_output

    print("\n" + "=" * 80)
    print(f"PERSONA: {persona_name.upper()}")
    print(f"TASK VARIANT: {task_variant.upper()}")
    print(f"RUN: {run_number}")
    print("=" * 80)

    print(
        "Task description characters:",
        len(task_description),
    )

    print(
        "Model:",
        getattr(agent.llm, "model", None),
    )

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
        "task_variant": task_variant,
        "run": run_number,

        "provider": args.provider,
        "model": getattr(agent.llm, "model", None),
        "temperature": args.temperature,

        "identity": identity.model_dump(),

        "identity_characters": sum(
            len(value)
            for value in identity.model_dump().values()
        ),

        "task_description": task_description,

        "task_description_characters": len(
            task_description
        ),

        "expected_output": expected_output,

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
    print(json.dumps(usage, indent=2, default=str))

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
        f"{record['task_variant']}_"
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

    print("\n" + "=" * 115)
    print("CONSTRAINT ENFORCEMENT EXPERIMENT SUMMARY")
    print("=" * 115)

    print(
        f"{'Persona':<12}"
        f"{'Task':<12}"
        f"{'Run':>5}"
        f"{'Task Chars':>12}"
        f"{'Prompt':>10}"
        f"{'Output':>10}"
        f"{'Total':>10}"
        f"{'Calls':>8}"
        f"{'Time(s)':>10}"
    )

    print("-" * 115)

    for record in records:

        usage = record["token_usage"]

        print(
            f"{record['persona']:<12}"
            f"{record['task_variant']:<12}"
            f"{record['run']:>5}"
            f"{record['task_description_characters']:>12}"
            f"{usage.get('prompt_tokens', 0):>10}"
            f"{usage.get('completion_tokens', 0):>10}"
            f"{usage.get('total_tokens', 0):>10}"
            f"{usage.get('successful_requests', 0):>8}"
            f"{record['elapsed_seconds']:>10.3f}"
        )


def save_summary(records, directory):

    summary = []

    for record in records:

        summary.append({
            "persona": record["persona"],
            "task_variant": record["task_variant"],
            "run": record["run"],
            "provider": record["provider"],
            "model": record["model"],
            "temperature": record["temperature"],
            "identity_characters": (
                record["identity_characters"]
            ),
            "task_description_characters": (
                record["task_description_characters"]
            ),
            "elapsed_seconds": (
                record["elapsed_seconds"]
            ),
            "token_usage": record["token_usage"],
        })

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

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    directory = OUTPUT_DIRECTORY / timestamp

    # Focus the default experiment on the two
    # personas selected for this comparison.
    persona_names = (
        ["generic", "detailed"]
        if args.persona == "all"
        else [args.persona]
    )

    task_variants = (
        list(TASK_VARIANTS)
        if args.task_variant == "all"
        else [args.task_variant]
    )

    total_executions = (
        len(persona_names)
        * len(task_variants)
        * args.runs
    )

    print("=" * 80)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 80)

    print("Personas:", persona_names)
    print("Task variants:", task_variants)
    print("Provider:", args.provider)
    print("Temperature:", args.temperature)
    print("Runs per combination:", args.runs)
    print("Total executions:", total_executions)

    print("\nTRIP REQUEST")
    print(request.model_dump_json(indent=2))

    records = []

    for run_number in range(1, args.runs + 1):

        for persona_name in persona_names:

            for task_variant in task_variants:

                record = execute_experiment(
                    persona_name=persona_name,
                    task_variant=task_variant,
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