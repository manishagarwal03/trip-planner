from trip_planner.config.settings import get_settings


def main() -> None:

    settings = get_settings()

    print("=" * 50)
    print("Application Configuration")
    print("=" * 50)

    print("Application:", settings.app_name)
    print("Environment:", settings.app_env)
    print("Log level:", settings.log_level)

    print("\nLLM Configuration")

    print("Provider:", settings.llm_provider)
    print("Model:", settings.get_model())
    print("Temperature:", settings.llm_temperature)
    print("Timeout:", settings.llm_timeout)
    print("Max tokens:", settings.llm_max_tokens)

    print("\nCredential Status")

    for provider in [
        "openai",
        "gemini",
        "groq",
        "openrouter",
        "tavily",
        "google_maps",
        "flightapi",
    ]:
        try:
            settings.get_api_key(provider)
            status = "Configured"
        except ValueError:
            status = "Not configured"

        print(f"{provider}: {status}")

    print("=" * 50)


if __name__ == "__main__":
    main()