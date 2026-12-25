from crewai.utilities.prompts import Prompts

from trip_planner.crews.travel import (
    create_travel_crew,
)

def main() -> None:
    crew = create_travel_crew(verbose=False)

    agent = crew.agents[0]
    task = crew.tasks[0]

    generator = Prompts(
        agent=agent,
        has_tools=bool(agent.tools),
        use_system_prompt=agent.use_system_prompt,
    )

    generated = generator.task_execution()

    for key, value in generated.model_dump().items():
        print("\n" + "=" * 60)
        print(key.upper())
        print("=" * 60)

        print(value)

    print("\nTASK PROMPT")
    print(task.prompt())


if __name__ == "__main__":
    main()