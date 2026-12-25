from trip_planner.crews.travel import create_travel_crew

def main() -> None:
    crew = create_travel_crew(verbose=False)

    agent = crew.agents[0]
    task = crew.tasks[0]

    print("=" * 60)
    print("AGENT ROLE")
    print("=" * 60)
    print(agent.role)

    print("\nAGENT GOAL")
    print(agent.goal)

    print("\nAGENT BACKSTORY")
    print(agent.backstory)

    print("\nTASK DESCRIPTION")
    print(task.description)

    print("\nEXPECTED OUTPUT")
    print(task.expected_output)

    print("\nGENERATED TASK PROMPT")
    print(task.prompt())


if __name__ == "__main__":
    main()