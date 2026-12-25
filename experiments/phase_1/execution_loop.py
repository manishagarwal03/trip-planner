import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from crewai.agent.planning_config import PlanningConfig

from trip_planner.crews.travel import create_travel_crew
from trip_planner.llm import LLMOverrides, create_llm

from trip_planner.models import (
    TravellerGroup,
    TripConstraints,
    TripPreferences,
    TripRequest,
)

from trip_planner.observability.llm_listener import (
    llm_trace_listener,
)


TRACE_DIRECTORY = Path("artifacts/traces")


def positive_int(value: str) -> int:

    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero"
        )

    return number


def non_negative_int(value: str) -> int:

    number = int(value)

    if number < 0:
        raise argparse.ArgumentTypeError(
            "Value must be zero or greater"
        )

    return number


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Experiment with CrewAI agent execution "
            "and planning configurations."
        )
    )

    # -----------------------------------------
    # Execution LLM configuration
    # -----------------------------------------

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default="openai",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
    )

    # -----------------------------------------
    # Agent execution configuration
    # -----------------------------------------

    parser.add_argument(
        "--max-iter",
        type=positive_int,
        default=5,
    )

    # -----------------------------------------
    # Planning configuration
    # -----------------------------------------

    parser.add_argument(
        "--planning-effort",
        choices=[
            "off",
            "low",
            "medium",
            "high",
        ],
        default="off",
    )

    parser.add_argument(
        "--planning-attempts",
        type=positive_int,
        default=2,
    )

    parser.add_argument(
        "--max-steps",
        type=positive_int,
        default=4,
    )

    parser.add_argument(
        "--max-replans",
        type=non_negative_int,
        default=1,
    )

    parser.add_argument(
        "--max-step-iterations",
        type=positive_int,
        default=3,
    )

    parser.add_argument(
        "--step-timeout",
        type=positive_int,
        default=60,
    )

    parser.add_argument(
        "--observe-steps",
        choices=[
            "auto",
            "true",
            "false",
        ],
        default="auto",
    )

    # -----------------------------------------
    # Optional separate planning LLM
    # -----------------------------------------

    parser.add_argument(
        "--planning-provider",
        choices=["openai", "gemini"],
        default=None,
    )

    parser.add_argument(
        "--planning-model",
        type=str,
        default=None,
    )

    # -----------------------------------------
    # Output configuration
    # -----------------------------------------

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = parser.parse_args()

    if args.planning_effort == "off" and (
        args.planning_provider is not None
        or args.planning_model is not None
    ):
        parser.error(
            "A planning provider or model requires "
            "planning to be enabled."
        )

    return args


def create_trip_request() -> TripRequest:

    return TripRequest(
        origin="Dubai",
        duration_days=5,

        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),

        constraints=TripConstraints(
            max_flight_hours=4,
        ),

        preferences=TripPreferences(
            travel_style="family",
            priority="travel_convenience",
        ),
    )


def create_planning_config(
    args: argparse.Namespace,
) -> PlanningConfig | None:

    if args.planning_effort == "off":
        return None

    observe_steps = {
        "auto": None,
        "true": True,
        "false": False,
    }[args.observe_steps]

    planning_llm = None

    # If no separate planning LLM is configured,
    # CrewAI uses the agent's execution LLM.

    if (
        args.planning_provider is not None
        or args.planning_model is not None
    ):

        planning_llm = create_llm(
            overrides=LLMOverrides(
                provider=(
                    args.planning_provider
                    or args.provider
                ),
                model=args.planning_model,
                temperature=args.temperature,
            )
        )

    return PlanningConfig(
        reasoning_effort=args.planning_effort,
        observe_steps=observe_steps,

        max_attempts=args.planning_attempts,
        max_steps=args.max_steps,

        max_replans=args.max_replans,
        max_step_iterations=args.max_step_iterations,
        step_timeout=args.step_timeout,

        llm=planning_llm,
    )


def print_configuration(
    args: argparse.Namespace,
    agent,
) -> None:

    print("\n" + "=" * 70)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 70)

    print("Provider:", args.provider)
    print(
        "Execution model:",
        getattr(agent.llm, "model", None),
    )
    print("Temperature:", args.temperature)
    print("Max iterations:", agent.max_iter)

    config = agent.planning_config

    print("Planning enabled:", config is not None)

    if config is None:
        return

    print("Planning effort:", config.reasoning_effort)

    print("\nPLANNING CONFIGURATION")

    # Exclude the LLM object because it may contain
    # provider clients and non-serializable objects.

    config_data = config.model_dump(
        exclude={"llm"},
    )

    print(
        json.dumps(
            config_data,
            indent=2,
            default=str,
        )
    )

    if config.llm is None:

        print(
            "Planning model:",
            "Same as execution model",
        )

    elif isinstance(config.llm, str):

        print("Planning model:", config.llm)

    else:

        print(
            "Planning model:",
            getattr(
                config.llm,
                "model",
                type(config.llm).__name__,
            ),
        )


def create_trace_path(
    args: argparse.Namespace,
) -> Path:

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    filename = (
        f"{args.provider}_"
        f"{args.planning_effort}_"
        f"{timestamp}.json"
    )

    return TRACE_DIRECTORY / filename


def print_token_usage(result) -> None:

    print("\n" + "=" * 70)
    print("TOKEN USAGE")
    print("=" * 70)

    usage = getattr(
        result,
        "token_usage",
        None,
    )

    if usage is None:

        print("Token usage not available")
        return

    if hasattr(usage, "model_dump"):

        print(
            json.dumps(
                usage.model_dump(),
                indent=2,
                default=str,
            )
        )

    else:

        print(usage)


def main() -> None:

    args = parse_args()

    request = create_trip_request()

    planning_config = create_planning_config(
        args
    )

    crew = create_travel_crew(
        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
        ),
        verbose=not args.quiet,
        max_iter=args.max_iter,
        planning_config=planning_config,
    )

    agent = crew.agents[0]

    print_configuration(
        args,
        agent,
    )

    print("\n" + "=" * 70)
    print("TRIP REQUEST")
    print("=" * 70)

    print(
        request.model_dump_json(
            indent=2
        )
    )

    trace_path = create_trace_path(args)

    llm_trace_listener.start()

    start = perf_counter()

    try:

        result = crew.kickoff(
            inputs={
                "trip_request": (
                    request.model_dump_json(
                        indent=2
                    )
                ),
            }
        )

    finally:

        elapsed = perf_counter() - start

        llm_trace_listener.stop()

        llm_trace_listener.save(
            trace_path
        )

        print("\n" + "=" * 70)
        print("EXECUTION SUMMARY")
        print("=" * 70)

        print(
            f"Elapsed: {elapsed:.3f} seconds"
        )

        print(
            json.dumps(
                llm_trace_listener.summary(),
                indent=2,
            )
        )

        llm_trace_listener.print_timeline()

        print("\nTrace file:", trace_path)

    print_token_usage(result)

    print("\n" + "=" * 70)
    print("FINAL OUTPUT")
    print("=" * 70)

    print(result.raw)


if __name__ == "__main__":
    main()