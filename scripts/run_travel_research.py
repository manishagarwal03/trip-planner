import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from trip_planner.agents.travel import create_travel_agent
from trip_planner.flows.travel_research import TravelResearchFlow
from trip_planner.llm import LLMOverrides
from trip_planner.models.trip import TripRequest
from trip_planner.models.research import TravelResearchPolicy
from trip_planner.models.travel_research import TravelResearchResult

from scripts.run_destination_discovery import (
    create_trip_request,
)


OUTPUT_DIRECTORY = Path(
    "artifacts/travel_research"
)


def positive_int(value: str) -> int:
    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError(
            "Value must be positive"
        )

    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run functional travel research"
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
        "--max-candidates",
        type=positive_int,
        default=10,
    )

    parser.add_argument(
        "--shortlist-size",
        type=positive_int,
        default=3,
    )

    parser.add_argument(
        "--max-options",
        type=positive_int,
        default=2,
    )

    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=16384,
    )

    parser.add_argument(
        "--request-file",
        type=Path,
        default=None,
    )

    parser.add_argument("--research-mode", choices=["tools", "llm-only"], default="tools")
    parser.add_argument("--research-policy", type=Path, default=None,
                        help="JSON overrides for per-stage tool budgets and discovery rounds")
    parser.add_argument("--max-iter", type=positive_int, default=15)

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    return parser.parse_args()


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def run_travel_research(
    request: TripRequest,
    overrides: LLMOverrides,
    max_candidates: int = 10,
    shortlist_size: int = 3,
    max_options: int = 2,
    verbose: bool = False,
    research_policy: TravelResearchPolicy | None = None,
    max_iter: int = 15,
) -> tuple[TravelResearchResult, list[dict]]:
    """Create one agent and execute a fresh travel research Flow."""

    agent = create_travel_agent(
        overrides=overrides,
        verbose=verbose,
        max_iter=max_iter if research_policy is not None else 5,
        planning_config=None,
    )

    flow = TravelResearchFlow(
        agent=agent,
        max_candidates=max_candidates,
        shortlist_size=shortlist_size,
        max_options_per_destination=max_options,
        verbose=verbose,
        research_policy=research_policy,
    )

    flow.state.request = request
    flow.kickoff()

    if flow.state.result is None:
        raise RuntimeError("Travel research flow returned no result")

    if "finalization" not in flow.state.completed_stages:
        raise RuntimeError("Travel research flow did not complete")

    return flow.state.result, flow.state.metrics


def print_summary(
    research: TravelResearchResult,
    metrics: list[dict],
    elapsed: float,
) -> None:

    print_section("TRAVEL RESEARCH SUMMARY")

    print(
        "Generated candidates:",
        research.candidate_validation.total_candidates,
    )

    print(
        "Accepted candidates:",
        research.candidate_validation.accepted_count,
    )

    print(
        "Rejected candidates:",
        research.candidate_validation.rejected_count,
    )

    validation = research.transportation_validation

    if validation is not None:

        print(
            "Transportation assessments:",
            len(validation.evaluated_destinations),
        )

        print(
            "Shortlisted destinations:",
            len(validation.shortlisted_destinations),
        )

        print("\nPROVISIONAL SHORTLIST\n")

        for index, destination in enumerate(
            validation.shortlisted_destinations,
            start=1,
        ):

            assessment = destination.assessment

            print(
                f"{index}. "
                f"{assessment.city_or_region}, "
                f"{assessment.country} "
                f"- Score: "
                f"{destination.provisional_score}"
            )

    if research.local_transportation is not None:

        print(
            "\nLocal transportation assessments:",
            len(
                research.local_transportation
                .assessments
            ),
        )

    print("\nUNRESOLVED REQUIREMENTS\n")

    for requirement in research.unresolved_requirements:

        print(f"- {requirement}")

    print("\nWARNINGS\n")

    for warning in research.warnings:

        print(f"- {warning}")

    print("\nEXECUTION METRICS\n")

    total_tokens = 0
    total_calls = 0

    for metric in metrics:
        usage = metric["token_usage"]
        tokens = usage.get("total_tokens", 0) or 0
        calls = usage.get("successful_requests", 0) or 0
        total_tokens += tokens
        total_calls += calls

        print(
            f"{metric['stage']} {metric.get('scope', '')}: "
            f"{metric['elapsed_seconds']}s, "
            f"{tokens} tokens, "
            f"{calls} successful calls"
        )

    print(
        f"\nTotal elapsed: {elapsed:.3f}s"
    )

    print(f"Total tokens: {total_tokens}")
    print(f"Total successful LLM calls: {total_calls}")
    for metric in metrics:
        if "tool_calls" in metric:
            print(f"{metric['stage']} / {metric['scope']}: {metric['tool_calls']}, "
                  f"failures={metric['tool_failures']}, denied={metric['tool_denied']}, "
                  f"evidence={metric['evidence_count']}")


def save_results(
    research: TravelResearchResult,
    metrics: list[dict],
    elapsed: float,
    *,
    metrics_only: bool = False,
) -> Path:

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    directory = OUTPUT_DIRECTORY / timestamp

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_path = directory / "travel_research.json"

    if not metrics_only:
        result_path.write_text(
            research.model_dump_json(indent=2),
            encoding="utf-8",
        )

    metrics_path = directory / "metrics.json"

    metrics_path.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(elapsed, 3),
                "stages": metrics,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return directory


def main() -> None:

    args = parse_args()

    if args.request_file is not None:

        request = TripRequest.model_validate_json(
            args.request_file.read_text(
                encoding="utf-8"
            )
        )

    else:

        request = create_trip_request()

    overrides = LLMOverrides(
        provider=args.provider,
        model=args.model,
        temperature=0.2,
        max_tokens=args.max_tokens,
    )

    print_section("TRIP REQUEST")

    print(
        request.model_dump_json(indent=2)
    )

    policy = None
    if args.research_mode == "tools":
        policy = (TravelResearchPolicy.model_validate_json(args.research_policy.read_text())
                  if args.research_policy else TravelResearchPolicy())
        # Fail fast rather than spending LLM tokens with missing credentials.
        from trip_planner.config.settings import get_settings
        settings = get_settings()
        if any(b.search_calls or b.extract_calls for b in (policy.discovery, policy.primary, policy.local)):
            settings.get_api_key("tavily")
        if any(b.maps_calls for b in (policy.discovery, policy.primary, policy.local)):
            settings.get_api_key("google_maps")

    start = perf_counter()

    research, metrics = run_travel_research(
        request=request,
        overrides=overrides,
        max_candidates=args.max_candidates,
        shortlist_size=args.shortlist_size,
        max_options=args.max_options,
        verbose=args.verbose,
        research_policy=policy,
        max_iter=args.max_iter,
    )

    elapsed = perf_counter() - start

    directory = save_results(
        research=research,
        metrics=metrics,
        elapsed=elapsed,
        metrics_only=policy is not None,
    )

    print_summary(
        research=research,
        metrics=metrics,
        elapsed=elapsed,
    )

    if policy is not None:
        print_section("RESEARCH RESULT (TRANSIENT)")
        print("Route data attribution: Google Maps. Estimates are provisional.")
        print(research.model_dump_json(indent=2))
        print(f"\nOnly execution metrics saved to: {directory}")
    else:
        print(f"\nResults saved to: {directory}")


if __name__ == "__main__":
    main()