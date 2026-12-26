import argparse

from functools import partial
from time import perf_counter

from trip_planner.crews.travel import create_travel_crew
from trip_planner.llm import LLMOverrides

from trip_planner.models.common import (
    Money,
    TravelStyle,
    TripPriority,
)

from trip_planner.models.trip import (
    TripRequest,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
)

from trip_planner.models.travel_inputs import DestinationDiscoveryInput

from trip_planner.models.discovery import (
    DestinationDiscoveryResult,
)

from trip_planner.services.candidate_validation import (
    validate_candidates,
)

from trip_planner.tasks.destination_discovery import (
    create_destination_discovery_task,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run destination discovery"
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
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_candidates < 1:
        parser.error(
            "--max-candidates must be greater than zero"
        )

    if args.max_tokens < 1:
        parser.error(
            "--max-tokens must be greater than zero"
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
            travel_style=TravelStyle.FAMILY,
            priority=TripPriority.TRAVEL_CONVENIENCE,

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


def main() -> None:
    args = parse_args()
    request = create_trip_request()

    task_factory = partial(
        create_destination_discovery_task,
        max_candidates=args.max_candidates,
        structured_output=True,
        typed_input=True,
    )

    crew = create_travel_crew(
        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=0.2,
            max_tokens=args.max_tokens,
        ),
        verbose=args.verbose,
        planning_config=None,
        task_factory=task_factory,
    )

    print("\nTRIP REQUEST\n")

    print(
        request.model_dump_json(indent=2)
    )

    start_time = perf_counter()
    task_input = DestinationDiscoveryInput(trip_request=request)
    result = crew.kickoff(inputs=task_input.to_crew_inputs())

    elapsed = perf_counter() - start_time
    discovery = result.pydantic

    if not isinstance(
        discovery,
        DestinationDiscoveryResult,
    ):

        print("\nRAW OUTPUT\n")
        print(result.raw)

        raise RuntimeError(
            "Destination discovery did not return "
            "the expected structured output."
        )

    print("\nSTRUCTURED DISCOVERY RESULT\n")

    print(
        discovery.model_dump_json(indent=2)
    )

    validation = validate_candidates(
        request=request,
        discovery=discovery,
        max_candidates=args.max_candidates,
    )

    print("\nCANDIDATE VALIDATION RESULT\n")

    print(
        validation.model_dump_json(indent=2)
    )

    print("\nEXECUTION SUMMARY\n")

    print(
        "Generated candidates:",
        validation.total_candidates,
    )

    print(
        "Accepted candidates:",
        validation.accepted_count,
    )

    print(
        "Rejected candidates:",
        validation.rejected_count,
    )

    print(
        "Elapsed seconds:",
        round(elapsed, 3),
    )

    print(
        "Token usage:",
        result.token_usage,
    )


if __name__ == "__main__":
    main()