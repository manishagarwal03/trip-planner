from textwrap import dedent
from crewai import Agent, Task

from trip_planner.models.transportation import (
    LocalTransportationResult,
)

def create_local_transportation_task(
    agent: Agent,
) -> Task:

    description = dedent(
        """
        INPUT DATA:

        {task_input}

        OBJECTIVE:

        Evaluate regional transportation and local
        mobility for the supplied destinations.

        CANDIDATE HANDLING:

        - Assess every supplied destination exactly once.

        - Preserve the original city_or_region and
          country values exactly.

        - Do not generate additional destinations.

        - Do not change the primary transportation
          assessment.

        SUPPORTING CONTEXT:

        - Use trip_request for the traveller requirements.
          The destinations field contains the destination
          contexts to assess. Research notes are supporting
          information, not additional candidates.

        - Use each original candidate's identity, suitability
          rationale, relevant experiences and feasibility
          questions, together with primary transportation
          assessments and provisional constraint evaluations.

        - Evaluate connectivity from the actual arrival hubs
          and travel to previously identified attractions.

        - Prefer primary options without known estimated
          constraint conflicts. Supplied options are
          provisional, not confirmation of feasibility.

        - Do not repeat primary transportation research.

        LOCAL MOBILITY:

        Identify relevant local transportation modes:

        - Metro, buses, trams and trains.

        - Taxis and ride-hailing.

        - Walking and pedestrian accessibility.

        - Rental cars and private drivers.

        Evaluate convenience, comfort, flexibility,
        accessibility, traffic and parking.

        Recommend a practical mobility strategy based
        on the traveller profile.

        REGIONAL TRANSPORTATION:

        - Identify important regional journeys between
          cities, towns and relevant attractions.

        - Estimate journey duration and distance where
          a reasonable basis exists.

        - Recommend suitable transportation modes.

        - Evaluate day-trip practicality.

        - Identify whether a single accommodation base
          or multiple bases would reduce travel fatigue.

        SELF-DRIVE:

        Evaluate relevant considerations including:

        - Road quality and terrain.

        - Driving difficulty and orientation.

        - Vehicle suitability.

        - Seasonal hazards.

        - Parking, fuel and charging infrastructure.

        - Self-drive versus private driver trade-offs.

        RESTRICTIONS:

        Identify relevant potential restrictions:

        - Driving licence recognition and IDP requirements.

        - Rental and insurance limitations.

        - Child passenger safety requirements.

        - Restricted roads, permits and access zones.

        - Seasonal closures and operating limitations.

        Do not present unverified regulations as
        definitive legal requirements.

        SAFETY AND ACCESSIBILITY:

        Evaluate traveller-specific considerations,
        including children, luggage, mobility, remote
        areas and mountain travel where applicable.

        COST:

        Provide an indicative total ground transportation
        cost range for the complete traveller group
        across the entire trip, where reasonable.

        Include airport transfers, regional journeys
        and local mobility.

        Exclude primary transportation fares already
        included in the supplied primary transportation context.

        Avoid double-counting transportation costs.

        Use null when a reasonable estimate is unavailable.

        RELIABILITY:

        No live booking/inventory provider is available.

        All estimates and operational information
        remain provisional.

        Identify information requiring verification.

        Preserve unresolved traveller requirements.

        Do not invent missing traveller information.

        SCOPE:

        Do not generate new destinations.

        Do not recommend specific hotels.

        Do not perform definitive visa analysis.

        Do not create detailed daily itineraries.

        Do not select a final destination.

        Keep each assessment concise and relevant.
        """
    ).strip()

    expected_output = dedent(
        """
        A structured local transportation result.

        Include one assessment for each supplied
        destination.

        Each assessment should contain:

        - Relevant local mobility options.

        - Important regional journeys.

        - Recommended mobility strategy.

        - Accommodation base strategy where relevant.

        - Self-drive considerations.

        - Potential restrictions.

        - Safety and accessibility considerations.

        - Indicative ground transportation group cost.

        - Verification requirements.

        Include unresolved requirements, assumptions
        and limitations.

        Preserve destination identities exactly.

        All information must remain provisional.
        """
    ).strip()

    return Task(
        name="local_transportation",
        description=description,
        expected_output=expected_output,
        agent=agent,
        output_pydantic=LocalTransportationResult,
    )