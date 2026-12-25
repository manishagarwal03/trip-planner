from crewai import Crew, Task
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.constants import NOT_SPECIFIED

from trip_planner.agents.travel import create_travel_agent


def main():
    agent = create_travel_agent(verbose=False)

    task_a = Task(
        description="Discover destination candidates",
        expected_output="Destination candidates",
        agent=agent,
    )

    task_a.output = TaskOutput(
        description=task_a.description,
        raw="Candidate A: Georgia\nCandidate B: Armenia",
        agent=agent.role,
    )

    task_outputs = [task_a.output]

    context_variants = {
        "implicit": NOT_SPECIFIED,
        "explicit": [task_a],
        "disabled_none": None,
        "disabled_empty_list": [],
    }

    for name, context in context_variants.items():
        task = Task(
            description="Research transportation",
            expected_output="Transportation report",
            agent=agent,
            context=context,
        )

        resolved_context = Crew._get_context(
            task,
            task_outputs,
        )

        print("\n" + "=" * 60)
        print("Context mode:", name)
        print("Context type:", type(task.context).__name__)
        print("Context value:", repr(task.context))
        print("Context truthiness:", bool(task.context))
        print("Resolved context:", repr(resolved_context))
        print("Context characters:", len(resolved_context))


if __name__ == "__main__":
    main()