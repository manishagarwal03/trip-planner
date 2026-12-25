import inspect

from trip_planner.llm import (
    create_llm,
    LLMOverrides,
)


def main() -> None:
    for provider in ["openai", "gemini"]:

        print("\n" + "=" * 50)
        print("Provider:", provider)

        llm = create_llm(
            overrides=LLMOverrides(
                provider=provider,
            )
        )

        print("Class:", type(llm).__name__)
        print("Module:", type(llm).__module__)
        print("Model:", llm.model)

        print(
            "Inheritance:",
            [
                cls.__name__
                for cls in type(llm).__mro__
            ],
        )

        print(
            "Call signature:",
            inspect.signature(llm.call),
        )

        print(
            "Source file:",
            inspect.getfile(type(llm)),
        )

        print("=" * 50)


if __name__ == "__main__":
    main()