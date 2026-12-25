import argparse
from time import perf_counter

from trip_planner.crews.travel import (
    create_travel_crew,
)

from trip_planner.llm import LLMOverrides

from trip_planner.models import (
    Money,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
    TripRequest,
)

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default=None,
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = parser.parse_args()

    request = TripRequest(
        origin="Dubai",
        duration_days=5,

        travellers=TravellerGroup(
            adults=2,
            children_ages=[9],
        ),

        constraints=TripConstraints(
            max_flight_hours=4,
            total_budget=Money(
                amount=15000,
                currency="AED",
            ),
        ),

        preferences=TripPreferences(
            travel_style="family",
            priority="travel_convenience",
            direct_flights_preferred=True,
            preferred_activities=[
                "Nature",
                "Adventure",
            ],
        ),

        unresolved_requirements=[
            "Travel dates",
        ],
    )

    crew = create_travel_crew(
        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
        ),
        verbose=not args.quiet,
    )

    print("\nTRIP REQUEST")
    print(request.model_dump_json(indent=2))

    start = perf_counter()

    result = crew.kickoff(
        inputs={
            "trip_request": request.model_dump_json(
                indent=2
            ),
        }
    )

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("CREW OUTPUT")
    print("=" * 60)

    print("Output type:", type(result).__name__)

    print("\nRaw output:")
    print(result.raw)

    print("\nPydantic output:")
    print(result.pydantic)

    print("\nJSON output:")
    print(result.json_dict)

    print("\nExecution metrics:")
    print(f"Latency: {elapsed:.3f} seconds")

    print("\nToken usage:")
    print(result.token_usage)

    print("\nIndividual task outputs:")

    for index, task_output in enumerate(
        result.tasks_output,
        start=1,
    ):
        print(f"\nTask {index}")
        print("Agent:", task_output.agent)
        print("Description:", task_output.description)
        print("Raw output:", task_output.raw)


if __name__ == "__main__":
    main()