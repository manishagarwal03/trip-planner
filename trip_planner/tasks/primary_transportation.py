from textwrap import dedent
from crewai import Agent, Task

from trip_planner.models.transportation import (
    PrimaryTransportationResult,
)


def create_primary_transportation_task(
    agent: Agent,
    max_options_per_destination: int = 2,
) -> Task:

    if max_options_per_destination < 1:
        raise ValueError(
            "max_options_per_destination must be positive"
        )

    description = dedent(
        f"""
        INPUT DATA:

        {{task_input}}

        OBJECTIVE:

        Research primary transportation options for
        every supplied destination candidate.

        Evaluate transportation from the traveller's
        origin to the destination and back.

        CANDIDATE HANDLING:

        - Assess every supplied candidate exactly once.

        - Preserve the original city_or_region and
          country values exactly.

        - Do not generate additional destinations.

        - Do not omit candidates because transportation
          information is incomplete.

        - Return an empty options list when no reasonable
          transportation option can be identified.

        SUPPORTING CONTEXT:

        - Use trip_request for the traveller requirements.
          The candidates field is the list to assess.
          Research notes are supporting context only,
          not additional destinations.

        - Use the suitability rationale, relevant experiences
          and feasibility questions from each candidate.

        - Consider the actual intended region, not just its
          nearest airport or train station.

        - Treat previous estimates, assumptions and limitations
          as provisional. Do not infer verified facts.

        TRANSPORTATION RESEARCH:

        For each destination, identify up to
        {max_options_per_destination} relevant options.

        Consider flights, trains, buses, ferries,
        self-drive and private transportation where
        applicable.

        For each option evaluate:

        - Departure and arrival transportation hubs.

        - Estimated outbound and return journey duration.

        - Whether a flight is likely to be nonstop.

        - Maximum estimated individual flight segment
          duration across outbound and return journeys.

        - Estimated total outbound door-to-door duration,
          including airport procedures and transfers.

        - Estimated round-trip transportation cost for
          the complete traveller group.

        - Convenience, advantages and disadvantages.

        - Information requiring verification.

        For each destination, also summarize the onward
        transfer from the arrival hub to the actual
        destination or region.

        CONSTRAINTS:

        - Respect mandatory traveller constraints.

        - Prefer options likely to meet those constraints.

        - Do not silently relax any constraint.

        - If only potentially conflicting options exist,
          describe them honestly.

        - Do not assign constraint compliance statuses.
          The application will evaluate constraints.

        ESTIMATION RULES:

        - All transportation information is provisional.

        - No live transportation providers are available.

        - Do not claim verified schedules, availability,
          fares or regulatory information.

        - Use null when a reasonable estimate cannot
          be provided.

        - Do not assume that missing information implies
          constraint satisfaction.

        - Express costs in the requested budget currency
          when a reasonable estimate is possible.

        - Clearly identify the basis of cost estimates.

        SCOPE:

        Do not research detailed regional or local mobility.

        Do not recommend hotels.

        Do not evaluate definitive visa eligibility.

        Do not create itineraries.

        Do not select or rank final destinations.

        Keep each assessment concise and decision-oriented.
        """
    ).strip()

    expected_output = dedent(
        """
        A structured primary transportation result.

        Include one assessment per supplied candidate.

        Preserve destination identities exactly.

        Include only relevant transportation options,
        estimated durations, indicative group costs,
        onward transfers and verification requirements.

        Use null for unavailable estimates.

        Include unresolved requirements, assumptions
        and limitations.

        All information must remain provisional.
        """
    ).strip()

    return Task(
        name="primary_transportation",
        description=description,
        expected_output=expected_output,
        agent=agent,
        output_pydantic=PrimaryTransportationResult,
    )
