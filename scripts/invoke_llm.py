import argparse
from time import perf_counter

from trip_planner.llm import (
    create_llm,
    LLMOverrides,
)


DEFAULT_PROMPT = """
You are a travel planning assistant.

Suggest three destinations suitable for a
family travelling from Dubai for five days.

For each destination, provide:
1. Destination name
2. Why it is suitable for families
3. Recommended activities

Do not invent live prices, flight availability
or visa requirements.

Keep the response under 200 words.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default=None,
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
    )

    args = parser.parse_args()

    llm = create_llm(
        overrides=LLMOverrides(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
        )
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise and reliable "
                "travel planning assistant."
            ),
        },
        {
            "role": "user",
            "content": args.prompt,
        },
    ]

    print("=" * 50)
    print("Model:", llm.model)
    print("Implementation:", type(llm).__name__)
    print("=" * 50)

    start = perf_counter()

    response = llm.call(messages=messages)
    elapsed = perf_counter() - start

    print("\nResponse:")
    print(response)

    print("\nExecution Metrics")
    print(f"Latency: {elapsed:.3f} seconds")

    get_usage = getattr(
        llm,
        "get_token_usage_summary",
        None,
    )

    if callable(get_usage):
        print("Token usage:", get_usage())
    else:
        print(
            "Token usage summary unavailable "
            "through this implementation."
        )


if __name__ == "__main__":
    main()