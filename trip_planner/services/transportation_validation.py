from trip_planner.models.common import TripPriority

from trip_planner.models.discovery import (
    DestinationCandidate,
)

from trip_planner.models.trip import TripRequest

from trip_planner.models.transportation import (
    ConstraintStatus,
    ConstraintEvaluation,
    ConvenienceLevel,
    TransportationMode,
    TransportationOption,
    PrimaryTransportationResult,
    EvaluatedTransportationOption,
    EvaluatedDestination,
    TransportationValidationResult,
)

from trip_planner.services.candidate_validation import (
    normalize_text,
    normalize_country,
)

def destination_key(
    city_or_region: str,
    country: str,
) -> tuple[str, str]:

    return (
        normalize_text(city_or_region),
        normalize_country(country),
    )


def evaluate_flight_duration(
    request: TripRequest,
    option: TransportationOption,
) -> ConstraintEvaluation:

    limit = request.constraints.max_flight_hours

    if limit is None:
        return ConstraintEvaluation(
            constraint="max_flight_hours",
            status=ConstraintStatus.NOT_APPLICABLE,
            explanation="No flight duration limit specified.",
        )

    if option.mode != TransportationMode.FLIGHT:
        return ConstraintEvaluation(
            constraint="max_flight_hours",
            status=ConstraintStatus.NOT_APPLICABLE,
            explanation="This option does not involve flights.",
        )

    estimate = option.estimated_max_flight_segment_hours

    if estimate is None:
        return ConstraintEvaluation(
            constraint="max_flight_hours",
            status=ConstraintStatus.UNKNOWN,
            explanation="Flight duration estimate unavailable.",
        )

    conflict = estimate > limit

    return ConstraintEvaluation(
        constraint="max_flight_hours",
        status=ConstraintStatus.UNKNOWN,
        estimated_conflict=conflict,
        explanation=(
            f"Estimated maximum flight segment is "
            f"{estimate} hours against a limit of "
            f"{limit} hours. Live verification required."
        ),
    )


def evaluate_direct_flight(
    request: TripRequest,
    option: TransportationOption,
) -> ConstraintEvaluation:

    if not request.constraints.direct_flights_only:
        return ConstraintEvaluation(
            constraint="direct_flights_only",
            status=ConstraintStatus.NOT_APPLICABLE,
            explanation="Nonstop flights are not mandatory.",
        )

    if option.mode != TransportationMode.FLIGHT:
        return ConstraintEvaluation(
            constraint="direct_flights_only",
            status=ConstraintStatus.NOT_APPLICABLE,
            explanation="This option does not involve flights.",
        )

    if option.nonstop is None:
        return ConstraintEvaluation(
            constraint="direct_flights_only",
            status=ConstraintStatus.UNKNOWN,
            explanation="Nonstop connectivity is unknown.",
        )

    return ConstraintEvaluation(
        constraint="direct_flights_only",
        status=ConstraintStatus.UNKNOWN,
        estimated_conflict=not option.nonstop,
        explanation=(
            "Likely nonstop flight; availability "
            "requires verification."
            if option.nonstop
            else
            "Estimated option involves a connection."
        ),
    )


def evaluate_transportation_budget(
    request: TripRequest,
    option: TransportationOption,
) -> ConstraintEvaluation:

    budget = request.constraints.total_budget

    if budget is None:
        return ConstraintEvaluation(
            constraint="total_budget",
            status=ConstraintStatus.NOT_APPLICABLE,
            explanation="No total budget specified.",
        )

    cost = option.estimated_round_trip_group_cost

    if cost is None:
        return ConstraintEvaluation(
            constraint="total_budget",
            status=ConstraintStatus.UNKNOWN,
            explanation="Transportation cost estimate unavailable.",
        )

    if cost.minimum.currency != budget.currency:
        return ConstraintEvaluation(
            constraint="total_budget",
            status=ConstraintStatus.UNKNOWN,
            explanation=(
                "Transportation cost and budget currencies "
                "differ. Currency conversion is required."
            ),
        )

    conflict = cost.minimum.amount > budget.amount

    return ConstraintEvaluation(
        constraint="total_budget",
        status=ConstraintStatus.UNKNOWN,
        estimated_conflict=conflict,
        explanation=(
            f"Estimated group transportation cost is "
            f"{cost.minimum.amount} to "
            f"{cost.maximum.amount} {budget.currency}. "
            f"Total trip budget is "
            f"{budget.amount} {budget.currency}. "
            "Full trip budget remains unverified."
        ),
    )


def calculate_provisional_score(
    request: TripRequest,
    option: TransportationOption,
    constraints: list[ConstraintEvaluation],
) -> float:

    score = 100.0

    # Estimated conflicts reduce research priority.
    # They are not treated as verified violations.

    for evaluation in constraints:

        if evaluation.status == ConstraintStatus.VIOLATED:
            return 0.0

        if evaluation.estimated_conflict:
            score -= 30.0

    # Convenience.

    convenience_penalties = {
        ConvenienceLevel.HIGH: 0.0,
        ConvenienceLevel.MEDIUM: 10.0,
        ConvenienceLevel.LOW: 20.0,
    }

    convenience_penalty = convenience_penalties[
        option.convenience
    ]

    priority = request.preferences.priority

    if priority == TripPriority.TRAVEL_CONVENIENCE:
        convenience_penalty *= 1.5

    score -= convenience_penalty

    # Total journey duration.

    journey_hours = option.estimated_door_to_door_hours

    if journey_hours is None:

        score -= 10.0

    else:

        duration_penalty = min(
            journey_hours * 1.5,
            25.0,
        )

        if priority == TripPriority.TRAVEL_CONVENIENCE:
            duration_penalty *= 1.5

        score -= duration_penalty

    # Direct flight preference.

    if (
        request.preferences.direct_flights_preferred
        and option.mode == TransportationMode.FLIGHT
        and option.nonstop is False
        and not request.constraints.direct_flights_only
    ):
        score -= 10.0

    # Estimated transportation share of total budget.

    budget = request.constraints.total_budget

    cost = option.estimated_round_trip_group_cost

    if (
        budget is not None
        and budget.amount > 0
        and cost is not None
        and cost.minimum.currency == budget.currency
    ):

        midpoint = (
            cost.minimum.amount
            + cost.maximum.amount
        ) / 2

        budget_share = float(
            midpoint / budget.amount
        )

        cost_penalty = min(
            budget_share * 20.0,
            30.0,
        )

        if priority == TripPriority.BUDGET:
            cost_penalty *= 1.5

        score -= cost_penalty

    elif budget is not None:

        score -= 5.0

    return round(
        max(0.0, min(score, 100.0)),
        2,
    )


def evaluate_option(
    request: TripRequest,
    option: TransportationOption,
) -> EvaluatedTransportationOption:

    constraints = [
        evaluate_flight_duration(request, option),
        evaluate_direct_flight(request, option),
        evaluate_transportation_budget(request, option),
    ]

    score = calculate_provisional_score(
        request=request,
        option=option,
        constraints=constraints,
    )

    return EvaluatedTransportationOption(
        option=option,
        constraints=constraints,
        provisional_score=score,
    )


def option_has_conflict(
    option: EvaluatedTransportationOption,
) -> bool:

    return any(
        evaluation.estimated_conflict
        or evaluation.status == ConstraintStatus.VIOLATED
        for evaluation in option.constraints
    )


def validate_transportation(
    request: TripRequest,
    candidates: list[DestinationCandidate],
    transportation: PrimaryTransportationResult,
    shortlist_size: int = 3,
    *,
    require_evidence: bool = False,
) -> TransportationValidationResult:

    if shortlist_size < 1:
        raise ValueError(
            "shortlist_size must be positive"
        )

    expected_destinations = {
        destination_key(
            candidate.city_or_region,
            candidate.country,
        )
        for candidate in candidates
    }

    seen_destinations = set()

    evaluated_destinations = []

    warnings = []

    for assessment in transportation.assessments:

        key = destination_key(
            assessment.city_or_region,
            assessment.country,
        )

        if key not in expected_destinations:

            warnings.append(
                f"Unexpected destination ignored: "
                f"{assessment.city_or_region}, "
                f"{assessment.country}"
            )

            continue

        if key in seen_destinations:

            warnings.append(
                f"Duplicate transportation assessment "
                f"ignored: {assessment.city_or_region}"
            )

            continue

        seen_destinations.add(key)

        evaluated_options = [
            evaluate_option(request, option)
            for option in assessment.options
        ]

        evaluated_options.sort(
            key=lambda item: item.provisional_score,
            reverse=True,
        )

        supported = [item for item in evaluated_options if (
            not require_evidence or (
                bool(item.option.evidence_ids)
                and (item.option.mode != TransportationMode.FLIGHT or (
                    (request.constraints.max_flight_hours is None or (
                        item.option.estimated_max_flight_segment_hours is not None
                        and bool(item.option.flight_duration_evidence_ids)
                    ))
                    and (not request.constraints.direct_flights_only or (
                        item.option.nonstop is not None
                        and bool(item.option.nonstop_evidence_ids)
                    ))
                ))
            )
        )]
        promising_options = [
            option
            for option in supported
            if not option_has_conflict(option)
        ]

        eligible = bool(promising_options)

        best_score = max(
            (
                option.provisional_score
                for option in promising_options
            ),
            default=0.0,
        )

        if not evaluated_options:

            warnings.append(
                f"No transportation options returned "
                f"for {assessment.city_or_region}."
            )

        elif not eligible and require_evidence and not supported:
            warnings.append(f"{assessment.city_or_region}: insufficient retrieved evidence for eligibility.")

        elif not eligible:

            warnings.append(
                f"{assessment.city_or_region} was not "
                "shortlisted because all estimated options "
                "have potential constraint conflicts. "
                "This is not a verified rejection."
            )

        evaluated_destinations.append(
            EvaluatedDestination(
                assessment=assessment,
                evaluated_options=evaluated_options,
                provisional_score=best_score,
                shortlist_eligible=eligible,
                evidence_status=(
                    "not_assessed" if not require_evidence else
                    "provisionally_eligible" if eligible else
                    "estimated_conflict" if supported else "insufficient_evidence"
                ),
            )
        )

    missing_destinations = (
        expected_destinations - seen_destinations
    )

    for city, country in sorted(missing_destinations):

        warnings.append(
            f"Missing transportation assessment: "
            f"{city}, {country}"
        )

    evaluated_destinations.sort(
        key=lambda item: item.provisional_score,
        reverse=True,
    )

    shortlisted_destinations = [
        destination
        for destination in evaluated_destinations
        if destination.shortlist_eligible
    ][:shortlist_size]

    return TransportationValidationResult(
        evaluated_destinations=evaluated_destinations,
        shortlisted_destinations=shortlisted_destinations,
        warnings=warnings,
    )