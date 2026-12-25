import inspect

import crewai.events as events


def main() -> None:

    event_names = [
        "LLMCallStartedEvent",
        "LLMCallCompletedEvent",
        "LLMCallFailedEvent",
        "AgentExecutionStartedEvent",
        "AgentExecutionCompletedEvent",
        "TaskStartedEvent",
        "TaskCompletedEvent",
        "CrewKickoffStartedEvent",
        "CrewKickoffCompletedEvent",
    ]

    for name in event_names:
        event = getattr(events, name, None)
        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        if event is None:
            print("Not exported")
            continue

        for field, definition in getattr(
            event, "model_fields", {}
        ).items():

            print(f"{field}: {definition.annotation}")

    listener = getattr(events, "BaseEventListener", None)

    if listener is not None:
        print("\nBASE EVENT LISTENER")
        print(inspect.getsource(listener))


if __name__ == "__main__":
    main()