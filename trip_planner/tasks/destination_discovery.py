from textwrap import dedent

from crewai import Agent, Task

from trip_planner.models.discovery import (
    DestinationDiscoveryResult,
)


def create_destination_discovery_task(
    agent: Agent,
    max_candidates: int = 10,
    structured_output: bool = False,
    *,
    typed_input: bool = False,
) -> Task:

    if max_candidates < 1:
        raise ValueError(
            "max_candidates must be greater than zero"
        )

    # Legacy experiments still use the original trip_request placeholder.
    input_section = (
        "INPUT DATA:\n\n{task_input}"
        if typed_input
        else "Analyze the following trip requirements:\n\n{trip_request}"
    )

    description = dedent(
        f"""
        OBJECTIVE:

        Discover a diverse pool of provisional travel
        destinations for subsequent feasibility research.

        CANDIDATE GENERATION:

        - Generate up to {max_candidates} unique
          destination candidates.

        - If a destination is already specified,
          focus only on that destination.

        - Consider domestic and international
          destinations unless explicitly restricted.

        - Consider both popular and lesser-known
          destinations.

        - Prioritize destinations aligned with traveller
          profile, duration, budget, activities and
          preferences.

        - Consider geographic proximity and likely
          transportation convenience.

        - Avoid unnecessary duplication of destinations
          with substantially similar experiences.

        ELIGIBILITY:

        - Respect all mandatory user constraints.

        - Do not include destinations from explicitly
          excluded countries.

        - Use standard English country names.

        - Return fewer candidates if necessary.

        - Return an empty candidate list if no suitable
          candidates can be identified.

        UNCERTAINTY:

        - Every candidate is provisional.

        - Do not claim confirmed flight duration,
          direct flight availability, budget compliance
          or visa eligibility.

        - Identify important feasibility questions
          requiring subsequent research.

        - Preserve unresolved traveller requirements.

        - Do not invent missing traveller information.

        SCOPE:

        Focus exclusively on destination discovery.

        Do not perform detailed transportation
        research.

        Do not recommend hotels.

        Do not create itineraries.

        Do not perform detailed budget analysis.

        Do not select a final destination.
        """
    ).strip()

    description = f"{input_section}\n\n{description}"

    expected_output = dedent(
        f"""
        A destination discovery result containing:

        1. Up to {max_candidates} provisional candidates.

           For each candidate provide:

           - City or region.
           - Country.
           - Brief suitability rationale.
           - Relevant experiences.
           - Important feasibility questions.

        2. Unresolved traveller requirements.

        3. Important assumptions.

        4. Assessment limitations.

        Include only potential destination candidates.

        Do not include rejected destinations.

        Keep candidate descriptions concise.

        Do not provide a final recommendation.
        """
    ).strip()

    return Task(
        name="destination_discovery",
        description=description,
        expected_output=expected_output,
        agent=agent,
        output_pydantic=(
            DestinationDiscoveryResult
            if structured_output
            else None
        ),
    )
