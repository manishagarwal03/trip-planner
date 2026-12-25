import json

from trip_planner.models import (
    Money,
    TravellerGroup,
    TripConstraints,
    TripPreferences,
    TripRequest,
    DestinationRecommendation,
    DestinationRecommendations,
    TripPlan,
)


def main() -> None:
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
            dietary_preferences=[
                "Vegetarian",
            ],
        ),
        unresolved_requirements=[
            "Travel dates",
        ],
    )

    print("=" * 50)
    print("TRIP REQUEST")
    print("=" * 50)

    print(request.model_dump_json(indent=2))

    print(
        "\nTotal travellers:",
        request.travellers.total_travellers,
    )

    print("\n" + "=" * 50)
    print("DESTINATION RECOMMENDATIONS")
    print("=" * 50)

    destinations = DestinationRecommendations(
        recommendations=[
            DestinationRecommendation(
                city="Tbilisi",
                country="Georgia",
                rationale=(
                    "Family-friendly destination "
                    "with cultural and nature experiences."
                ),
                recommended_activities=[
                    "Explore the old town",
                    "Visit mountain landscapes",
                ],
                estimated_flight_hours=3.5,
            ),
        ],
        warnings=[
            "Flight duration has not been verified.",
        ],
    )

    print(destinations.model_dump_json(indent=2))

    plan = TripPlan(
        request=request,
        selected_destination=(
            destinations.recommendations[0]
        ),
        warnings=destinations.warnings,
    )

    print("\n" + "=" * 50)
    print("TRIP PLAN")
    print("=" * 50)

    print(plan.model_dump_json(indent=2))

    print("\n" + "=" * 50)
    print("JSON SCHEMA")
    print("=" * 50)

    print(
        json.dumps(
            DestinationRecommendations.model_json_schema(),
            indent=2,
        )
    )

    print("\n" + "=" * 50)
    print("SERIALIZATION ROUND TRIP")
    print("=" * 50)

    serialized = plan.model_dump_json()

    restored = TripPlan.model_validate_json(
        serialized
    )

    assert restored == plan

    print("Serialization successful.")


if __name__ == "__main__":
    main()