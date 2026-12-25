from textwrap import dedent

from crewai import Agent, Task

from trip_planner.tasks.travel import (
    create_destination_research_task,
)


STRICT_CONSTRAINT_INSTRUCTIONS = dedent("""
    MANDATORY CONSTRAINT ENFORCEMENT:

    - Mandatory constraints are eligibility filters,
      not ranking preferences.

    - Apply mandatory constraints before evaluating
      or ranking destination candidates.

    - Never include a destination from an explicitly
      excluded country in the recommendation list,
      transportation options, recommendation comparison
      or final recommendation.

    - Excluded countries may be acknowledged in the
      requirements summary, but must not be presented
      as candidate destinations.

    - The requested maximum of three recommendations
      is an upper limit, not a required count.

    - Return fewer than three recommendations if
      fewer suitable candidates can be identified.

    - If no suitable destination can be identified,
      explicitly report that no eligible candidate
      was found. Do not relax mandatory constraints.

    - Distinguish between:
        1. Confirmed constraint compliance.
        2. Confirmed constraint violation.
        3. Constraint compliance requiring verification.

    - Never recommend a candidate with a known
      mandatory constraint violation.

    - If compliance cannot be established using
      available information, clearly identify the
      candidate as provisional and requiring
      verification.

    - Do not claim that a destination satisfies the
      maximum flight duration unless sufficient
      supporting information is available.

    - Treat estimated flight durations as unverified
      estimates, not confirmed compliance.

    - Do not claim current flight availability
      without access to verified flight information.

    - Do not claim budget compliance without
      sufficient supporting cost information.

    - Do not assume passport nationality or visa
      eligibility when nationality is unspecified.

    - Before returning the final report, check that
      every recommended destination satisfies the
      known mandatory constraints and that any
      unresolved feasibility is clearly disclosed.
""").strip()


def create_baseline_task(agent: Agent) -> Task:
    return create_destination_research_task(agent)


def create_strict_constraint_task(agent: Agent) -> Task:
    task = create_destination_research_task(agent)

    marker = "SCOPE:"
    if task.description.count(marker) != 1:
        raise ValueError(
            "Expected exactly one SCOPE section "
            "in the baseline task description."
        )

    task.description = task.description.replace(
        marker,
        (
            f"{STRICT_CONSTRAINT_INSTRUCTIONS}"
            f"\n\n{marker}"
        ),
        1,
    )

    return task


TASK_VARIANTS = {
    "baseline": create_baseline_task,
    "strict": create_strict_constraint_task,
}