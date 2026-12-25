from crewai import LLM
from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, ConfigDict, Field

from trip_planner.config.settings import (
    Provider,
    Settings,
    get_settings,
)

class LLMOverrides(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    provider: Provider | None = None

    model: str | None = Field(
        default=None,
        min_length=1,
    )

    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
    )

    timeout: int | None = Field(
        default=None,
        gt=0,
    )

    max_tokens: int | None = Field(
        default=None,
        gt=0,
    )


def create_llm(
    settings: Settings | None = None,
    overrides: LLMOverrides | None = None,
) -> BaseLLM:

    settings = (
        settings if settings is not None
        else get_settings()
    )

    overrides = (
        overrides if overrides is not None
        else LLMOverrides()
    )

    provider = (
        overrides.provider
        or settings.llm_provider
    )

    if provider not in {"openai", "gemini"}:
        raise NotImplementedError(
            f"Provider integration not enabled: {provider}"
        )

    model = (
        overrides.model
        or settings.get_model(provider)
    )

    temperature = (
        overrides.temperature
        if overrides.temperature is not None
        else settings.llm_temperature
    )

    timeout = (
        overrides.timeout
        if overrides.timeout is not None
        else settings.llm_timeout
    )

    max_tokens = (
        overrides.max_tokens
        if overrides.max_tokens is not None
        else settings.llm_max_tokens
    )

    api_key = settings.get_api_key(provider)
    model_id = f"{provider}/{model}"

    kwargs = {
        "model": model_id,
        "api_key": api_key,
        "temperature": temperature,
        "timeout": timeout,
    }

    if provider == "gemini":
        kwargs["max_output_tokens"] = max_tokens
    else:
        kwargs["max_tokens"] = max_tokens

    return LLM(**kwargs)