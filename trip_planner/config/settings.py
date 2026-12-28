from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


Provider = Literal[
    "openai",
    "gemini",
    "groq",
    "openrouter",
]


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    # --------------------------------------------------
    # Application configuration
    # --------------------------------------------------

    app_name: str = "trip-planner"

    app_env: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    # --------------------------------------------------
    # LLM configuration
    # --------------------------------------------------

    llm_provider: Provider = "openai"

    llm_model: str | None = Field(
        default=None,
        min_length=1,
    )

    llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )

    llm_timeout: int = Field(
        default=60,
        gt=0,
    )

    llm_max_tokens: int = Field(
        default=4096,
        gt=0,
    )

    # --------------------------------------------------
    # Provider-specific default models
    # --------------------------------------------------

    openai_default_model: str = "gpt-4o-mini"
    gemini_default_model: str = "gemini-3.6-flash"
    groq_default_model: str | None = None
    openrouter_default_model: str | None = None

    # --------------------------------------------------
    # Provider credentials
    # --------------------------------------------------

    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    google_maps_api_key: SecretStr | None = None
    flightapi_api_key: SecretStr | None = None

    # --------------------------------------------------
    # Model resolution
    # --------------------------------------------------

    def get_model(
        self,
        provider: Provider | None = None,
    ) -> str:

        selected_provider = provider or self.llm_provider

        if (
            selected_provider == self.llm_provider
            and self.llm_model is not None
        ):
            return self.llm_model

        default_models = {
            "openai": self.openai_default_model,
            "gemini": self.gemini_default_model,
            "groq": self.groq_default_model,
            "openrouter": self.openrouter_default_model,
        }

        model = default_models.get(selected_provider)

        if not model:
            raise ValueError(
                f"No default model configured for "
                f"{selected_provider}"
            )

        return model

    # --------------------------------------------------
    # Credential resolution
    # --------------------------------------------------

    def get_api_key(
        self,
        provider: str | None = None,
    ) -> str:

        selected_provider = provider or self.llm_provider

        api_keys = {
            "openai": self.openai_api_key,
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "openrouter": self.openrouter_api_key,
            "tavily": self.tavily_api_key,
            "google_maps": self.google_maps_api_key,
            "flightapi": self.flightapi_api_key,
        }

        if selected_provider not in api_keys:
            raise ValueError(
                f"Unsupported provider: {selected_provider}"
            )

        secret = api_keys[selected_provider]

        if secret is None:
            raise ValueError(
                f"API key missing for {selected_provider}"
            )

        value = secret.get_secret_value().strip()

        if not value:
            raise ValueError(
                f"API key missing for {selected_provider}"
            )

        return value


# --------------------------------------------------
# Cached application settings
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()