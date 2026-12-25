
import argparse
import json

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from crewai import Crew, Task
from crewai.utilities.constants import NOT_SPECIFIED

from experiments.phase_1.personas import PERSONAS
from experiments.phase_1.persona_effectiveness import (
    create_trip_request,
    serialize_usage,
)

from trip_planner.crews.travel_research import (
    create_travel_research_crew,
)
from trip_planner.llm import LLMOverrides


OUTPUT_DIRECTORY = Path(
    "artifacts/experiments/task_context"
)


def positive_int(value: str) -> int:
    parsed = int(value)

    if parsed < 1:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero"
        )

    return parsed


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="CrewAI task context experiment"
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default="gemini",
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
        "--max-tokens",
        type=positive_int,
        default=8192,
    )

    parser.add_argument(
        "--max-candidates",
        type=positive_int,
        default=3,
    )

    parser.add_argument(
        "--context-mode",
        choices=[
            "implicit",
            "explicit",
            "disabled",
            "all",
        ],
        default="explicit",
    )

    parser.add_argument(
        "--persona",
        choices=list(PERSONAS.keys()),
        default="detailed",
    )

    parser.add_argument(
        "--capture-messages",
        action="store_true",
        help="Capture completed task message histories",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    return parser.parse_args()


def inspect_task_context(task: Task) -> dict:

    context = task.context

    if context is NOT_SPECIFIED:

        context_type = "implicit"
        context_ids = None

    elif context is None:

        context_type = "disabled"
        context_ids = None

    elif isinstance(context, list):

        context_type = (
            "explicit" if context else "disabled"
        )

        context_ids = [
            str(item.id)
            for item in context
        ]

    else:

        raise TypeError(
            f"Unexpected context type: {type(context)}"
        )

    return {
        "context_type": context_type,
        "context_python_type": type(context).__name__,
        "context_task_ids": context_ids,
        "context_truthiness": bool(context),
        "context_explicitly_configured": (
            "context" in task.model_fields_set
        ),
    }


def inspect_crew(crew: Crew) -> dict:

    print_section("CREW CONFIGURATION")

    agent_object_ids = {
        id(task.agent)
        for task in crew.tasks
    }

    llm_object_ids = {
        id(task.agent.llm)
        for task in crew.tasks
        if task.agent is not None
    }

    config = {
        "process": str(crew.process),
        "agent_count": len(crew.agents),
        "task_count": len(crew.tasks),
        "memory_enabled": crew.memory,
        "cache_enabled": crew.cache,
        "same_agent_instance": (
            len(agent_object_ids) == 1
        ),
        "same_llm_instance": (
            len(llm_object_ids) == 1
        ),
    }

    for key, value in config.items():
        print(f"{key}: {value}")

    task_configs = []

    for index, task in enumerate(
        crew.tasks,
        start=1,
    ):

        agent = task.agent

        context_config = inspect_task_context(
            task
        )

        task_config = {
            "task_number": index,
            "task_id": str(task.id),
            "agent_id": str(agent.id),
            "agent_role": agent.role,
            "agent_object_id": id(agent),
            "llm_object_id": id(agent.llm),
            **context_config,
            "description": task.description,
            "expected_output": task.expected_output,
            "description_characters": len(
                task.description
            ),
            "expected_output_characters": len(
                task.expected_output
            ),
        }

        print(f"\nTASK {index}")

        print(
            "Context type:",
            context_config["context_type"],
        )

        print(
            "Context task IDs:",
            context_config["context_task_ids"],
        )

        print(
            "Agent object ID:",
            id(agent),
        )

        task_configs.append(task_config)

    config["tasks"] = task_configs

    return config


def serialize_message(message):

    if hasattr(message, "model_dump"):
        return message.model_dump(mode="json")

    if isinstance(message, dict):
        return deepcopy(message)

    return str(message)


def inspect_messages(
    output,
    capture_messages: bool,
) -> dict:

    messages = getattr(
        output,
        "messages",
        None,
    ) or []

    message_count = len(messages)

    print("Message count:", message_count)

    if not capture_messages:

        return {
            "message_count": message_count,
            "messages_captured": False,
        }

    serialized_messages = [
        serialize_message(message)
        for message in messages
    ]

    print("\nMESSAGE HISTORY")

    for index, message in enumerate(
        serialized_messages,
        start=1,
    ):

        print(f"\nMESSAGE {index}")

        print(
            json.dumps(
                message,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )

    return {
        "message_count": message_count,
        "messages_captured": True,
        "messages": serialized_messages,
    }


def inspect_outputs(
    crew: Crew,
    result,
    capture_messages: bool,
) -> list[dict]:

    print_section("INDIVIDUAL TASK OUTPUTS")

    task_outputs = []

    for index, output in enumerate(
        result.tasks_output,
        start=1,
    ):

        task = crew.tasks[index - 1]

        raw_output = output.raw or ""

        print_section(f"TASK {index} OUTPUT")

        print("Agent:", output.agent)

        print(
            "Output format:",
            output.output_format,
        )

        print(
            "Output characters:",
            len(raw_output),
        )

        print("\nRAW OUTPUT:\n")
        print(raw_output)

        message_config = inspect_messages(
            output=output,
            capture_messages=capture_messages,
        )

        pydantic_output = (
            output.pydantic.model_dump(
                mode="json"
            )
            if output.pydantic is not None
            else None
        )

        prompt_context = getattr(
            task,
            "prompt_context",
            None,
        ) or ""

        print(
            "Resolved context characters:",
            len(prompt_context),
        )

        record = {
            "task_number": index,
            "task_id": str(task.id),
            "agent": output.agent,
            "description": output.description,
            "output_format": str(
                output.output_format
            ),
            "raw": raw_output,
            "pydantic": pydantic_output,
            "json_dict": output.json_dict,
            "output_characters": len(raw_output),
            "prompt_context_characters": len(
                prompt_context
            ),
            **message_config,
        }

        if capture_messages:
            record["prompt_context"] = prompt_context

        task_outputs.append(record)

    return task_outputs


def execute_experiment(
    context_mode: str,
    request,
    args: argparse.Namespace,
) -> dict:

    print_section(
        f"CONTEXT EXPERIMENT: {context_mode.upper()}"
    )

    overrides = LLMOverrides(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    crew = create_travel_research_crew(
        overrides=overrides,
        verbose=args.verbose,
        max_iter=5,
        planning_config=None,
        identity=PERSONAS[args.persona],
        max_candidates=args.max_candidates,
        context_mode=context_mode,
    )

    crew_config = inspect_crew(crew)

    print_section("EXECUTING CREW")

    start_time = perf_counter()

    result = crew.kickoff(
        inputs={
            "trip_request": request.model_dump_json(
                indent=2
            )
        }
    )

    elapsed_seconds = (
        perf_counter() - start_time
    )

    task_outputs = inspect_outputs(
        crew=crew,
        result=result,
        capture_messages=args.capture_messages,
    )

    token_usage = serialize_usage(
        getattr(result, "token_usage", None)
    )

    crew_raw_output = result.raw or ""

    final_matches_last_task = (
        bool(result.tasks_output)
        and crew_raw_output
        == result.tasks_output[-1].raw
    )

    print_section("EXECUTION SUMMARY")

    print(
        "Elapsed seconds:",
        round(elapsed_seconds, 3),
    )

    print(
        "Final output matches last task:",
        final_matches_last_task,
    )

    print(
        json.dumps(
            token_usage,
            indent=2,
            default=str,
        )
    )

    return {
        "experiment": "task_context",
        "context_mode": context_mode,
        "provider": args.provider,
        "model": getattr(
            crew.agents[0].llm,
            "model",
            None,
        ),
        "persona": args.persona,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_candidates": args.max_candidates,
        "capture_messages": args.capture_messages,
        "trip_request": request.model_dump(
            mode="json"
        ),
        "crew_config": crew_config,
        "task_outputs": task_outputs,
        "crew_output": crew_raw_output,
        "final_matches_last_task": (
            final_matches_last_task
        ),
        "elapsed_seconds": round(
            elapsed_seconds,
            3,
        ),
        "token_usage": token_usage,
    }


def save_json(
    data,
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("\nSaved:", output_path)


def create_summary_record(record: dict) -> dict:

    return {
        "context_mode": record["context_mode"],
        "provider": record["provider"],
        "model": record["model"],
        "persona": record["persona"],
        "max_candidates": record["max_candidates"],
        "max_tokens": record["max_tokens"],
        "temperature": record["temperature"],
        "elapsed_seconds": record["elapsed_seconds"],
        "token_usage": record["token_usage"],
        "same_agent_instance": record[
            "crew_config"
        ]["same_agent_instance"],
        "same_llm_instance": record[
            "crew_config"
        ]["same_llm_instance"],
        "final_matches_last_task": record[
            "final_matches_last_task"
        ],
        "tasks": [
            {
                "task_number": task["task_number"],
                "output_characters": task[
                    "output_characters"
                ],
                "message_count": task[
                    "message_count"
                ],
                "prompt_context_characters": task[
                    "prompt_context_characters"
                ],
            }
            for task in record["task_outputs"]
        ],
    }


def print_comparison(records: list[dict]) -> None:

    print_section("CONTEXT EXPERIMENT COMPARISON")

    header = (
        f"{'Mode':<12}"
        f"{'Prompt':>12}"
        f"{'Completion':>12}"
        f"{'Reasoning':>12}"
        f"{'Total':>12}"
        f"{'Calls':>10}"
        f"{'Time(s)':>12}"
    )

    print(header)
    print("-" * len(header))

    for record in records:

        usage = record["token_usage"]

        prompt = usage.get("prompt_tokens", 0) or 0

        completion = usage.get(
            "completion_tokens", 0
        ) or 0

        reasoning = usage.get(
            "reasoning_tokens", 0
        ) or 0

        total = usage.get("total_tokens", 0) or 0

        calls = usage.get(
            "successful_requests", 0
        ) or 0

        print(
            f"{record['context_mode']:<12}"
            f"{prompt:>12,}"
            f"{completion:>12,}"
            f"{reasoning:>12,}"
            f"{total:>12,}"
            f"{calls:>10,}"
            f"{record['elapsed_seconds']:>12.3f}"
        )

    print("\nTASK MESSAGE AND CONTEXT SIZES")

    for record in records:

        print(
            f"\nMode: {record['context_mode']}"
        )

        for task in record["task_outputs"]:

            print(
                f"  Task {task['task_number']}: "
                f"messages={task['message_count']}, "
                f"context_chars="
                f"{task['prompt_context_characters']:,}, "
                f"output_chars="
                f"{task['output_characters']:,}"
            )


def main() -> None:

    args = parse_args()

    context_modes = (
        ["implicit", "explicit", "disabled"]
        if args.context_mode == "all"
        else [args.context_mode]
    )

    request = create_trip_request()

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_directory = (
        OUTPUT_DIRECTORY / timestamp
    )

    print_section("TASK CONTEXT EXPERIMENT")

    print("Provider:", args.provider)
    print("Model override:", args.model)
    print("Persona:", args.persona)
    print("Context modes:", context_modes)
    print("Max candidates:", args.max_candidates)
    print("Max tokens:", args.max_tokens)
    print("Capture messages:", args.capture_messages)

    print("\nTRIP REQUEST:\n")
    print(request.model_dump_json(indent=2))

    records = []

    for context_mode in context_modes:

        record = execute_experiment(
            context_mode=context_mode,
            request=request,
            args=args,
        )

        records.append(record)

        save_json(
            record,
            output_directory / f"{context_mode}.json",
        )

    save_json(
        [
            create_summary_record(record)
            for record in records
        ],
        output_directory / "summary.json",
    )

    print_comparison(records)


if __name__ == "__main__":
    main()