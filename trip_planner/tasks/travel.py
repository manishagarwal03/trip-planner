from crewai import Agent, Task
from textwrap import dedent


def create_destination_research_task(
    agent: Agent,
) -> Task:

    return Task(
        description=dedent("""
            Analyze the following trip requirements:

            {trip_request}

            OBJECTIVE:

            Identify suitable travel destinations and
            transportation options based on the provided
            requirements.

            DESTINATION RESEARCH:

            - If a destination is already specified, focus
              on that destination and its accessibility.
            - If no destination is specified, recommend up
              to three suitable destinations.
            - Consider both domestic and international
              destinations unless explicitly restricted.
            - Evaluate destinations against trip duration,
              budget, traveller profile and preferences.

            TRANSPORTATION RESEARCH:

            - Identify suitable transportation modes,
              including flights, trains, buses, ferries
              and road travel, where applicable.
            - Estimate journey duration for each relevant
              transportation option, if known.
            - Consider transfers, layovers, accessibility
              and overall travel convenience.
            - Explain the trade-offs between relevant
              transportation options.

            CONSTRAINTS AND RELIABILITY:

            - Respect all mandatory constraints.
            - Prioritize stated user preferences.
            - Do not introduce additional mandatory
              constraints based on assumptions.
            - Clearly disclose assumptions and unresolved
              requirements.
            - Distinguish estimates from verified facts.
            - Do not fabricate current prices, schedules,
              availability or visa requirements.
            - If no suitable option satisfies all mandatory
              constraints, explain the conflict instead of
              silently relaxing the constraints.
            - Flag any information that requires further
              verification.

            SCOPE:

            Focus on destination suitability, transportation
            and travel logistics.

            Do not create a detailed daily itinerary,
            recommend specific hotels or make definitive
            visa eligibility assessments.
        """).strip(),

        expected_output=dedent("""
            A structured travel research report containing:

            1. Requirements summary.

            2. Destination recommendations:
               - Destination city or region and country.
               - Rationale for suitability.
               - Alignment with traveller requirements.
               - Relevant attractions and experiences.
               - Important destination considerations.

            3. Transportation options for each destination:
               - Transportation mode.
               - Estimated journey duration, if known.
               - Connectivity and transfer considerations.
               - Advantages and disadvantages.

            4. Recommendation comparison:
               - Travel convenience.
               - Suitability for trip duration.
               - Alignment with budget and preferences.
               - Important trade-offs.

            5. Final recommendation with rationale.

            6. Assumptions, unresolved requirements,
               warnings and information requiring
               verification.
        """).strip(),

        agent=agent,
    )