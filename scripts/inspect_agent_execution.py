import inspect

from crewai import Agent, Task
from trip_planner.agents.travel import (
    create_travel_agent,
)


def print_section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def inspect_method(target, method_name: str) -> None:
    target_name = getattr(
        target,
        "__name__",
        type(target).__name__,
    )

    print_section(
        f"{target_name}.{method_name}"
    )

    method = getattr(
        target,
        method_name,
        None,
    )

    if method is None:
        print("Method not available")
        return

    try:
        print("Signature:")
        print(inspect.signature(method))

        print("\nSource:")
        print(inspect.getsource(method))

    except (TypeError, OSError, ValueError) as exc:
        print(
            f"Unable to inspect method: {exc}"
        )


def inspect_task_execution() -> None:
    inspect_method(
        Task,
        "execute_sync",
    )

    inspect_method(
        Task,
        "_execute_core",
    )


def inspect_agent_execution() -> None:
    methods = [
        "execute_task",
        "_execute_task",
        "_prepare_task_execution",
        "_execute_without_timeout",
        "create_agent_executor",
        "_create_agent_executor",
    ]

    for method_name in methods:

        inspect_method(
            Agent,
            method_name,
        )


def inspect_executor(agent: Agent) -> None:
    print_section("AGENT EXECUTOR")

    executor = getattr(
        agent,
        "agent_executor",
        None,
    )

    if executor is None:
        print(
            "Executor has not been initialized"
        )

        return

    executor_class = type(executor)

    print(
        "Executor class:",
        executor_class.__name__,
    )

    print(
        "Executor module:",
        executor_class.__module__,
    )

    print("\nMethod resolution order:")

    for cls in executor_class.__mro__:
        print(
            f"  {cls.__module__}.{cls.__name__}"
        )

    print_section("EXECUTOR AVAILABLE METHODS")

    for name, method in inspect.getmembers(
        executor_class,
        predicate=inspect.isroutine,
    ):

        if name.startswith("__"):
            continue

        print(name)

    methods = [
        "invoke",
        "_invoke_loop",
        "_initialize_messages",
        "_prepare_messages",
        "_format_prompt",
        "_get_llm_response",
        "_handle_context_length",
        "_handle_context_window",
        "_summarize_messages",
    ]

    for method_name in methods:
        if hasattr(
            executor_class,
            method_name,
        ):

            inspect_method(
                executor_class,
                method_name,
            )

    print_section("EXECUTOR STATE")

    for attribute in [
        "messages",
        "prompt",
        "iterations",
        "max_iter",
        "respect_context_window",
    ]:

        if hasattr(executor, attribute):
            print(
                f"{attribute}:",
                repr(
                    getattr(
                        executor,
                        attribute,
                    )
                ),
            )


def inspect_llm(agent: Agent) -> None:
    print_section("LLM IMPLEMENTATION")

    llm = agent.llm

    print("LLM class:", type(llm).__name__)
    print("LLM module:", type(llm).__module__)
    print("Model:", getattr(llm, "model", None))
    print("\nMethod resolution order:")

    for cls in type(llm).__mro__:
        print(
            f"  {cls.__module__}.{cls.__name__}"
        )

    inspect_method(
        type(llm),
        "call",
    )


def main() -> None:
    agent = create_travel_agent(
        verbose=False,
        planning_config=None,
    )

    inspect_task_execution()
    inspect_agent_execution()
    inspect_executor(agent)
    inspect_llm(agent)

if __name__ == "__main__":
    main()