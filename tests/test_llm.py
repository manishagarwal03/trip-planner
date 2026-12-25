from unittest.mock import patch

import pytest

from pydantic import ValidationError

from trip_planner.config.settings import Settings
from trip_planner.llm import (
    create_llm,
    LLMOverrides,
)


@pytest.fixture
def settings():

    return Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model=None,
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        openai_default_model="gpt-4o-mini",
        gemini_default_model="gemini-test-model",
        llm_temperature=0.2,
        llm_timeout=60,
        llm_max_tokens=4096,
    )


@patch("trip_planner.llm.LLM")
def test_default_llm(mock_llm, settings):

    result = create_llm(settings=settings)

    mock_llm.assert_called_once_with(
        model="openai/gpt-4o-mini",
        api_key="test-openai-key",
        temperature=0.2,
        timeout=60,
        max_tokens=4096,
    )

    assert result is mock_llm.return_value


@patch("trip_planner.llm.LLM")
def test_provider_override(mock_llm, settings):

    create_llm(
        settings=settings,
        overrides=LLMOverrides(
            provider="gemini",
        ),
    )

    mock_llm.assert_called_once_with(
        model="gemini/gemini-test-model",
        api_key="test-gemini-key",
        temperature=0.2,
        timeout=60,
        max_output_tokens=4096,
    )


@patch("trip_planner.llm.LLM")
def test_model_override(mock_llm, settings):

    create_llm(
        settings=settings,
        overrides=LLMOverrides(
            model="custom-model",
        ),
    )

    assert (
        mock_llm.call_args.kwargs["model"]
        == "openai/custom-model"
    )


@patch("trip_planner.llm.LLM")
def test_zero_temperature(mock_llm, settings):

    create_llm(
        settings=settings,
        overrides=LLMOverrides(
            temperature=0.0,
        ),
    )

    assert (
        mock_llm.call_args.kwargs["temperature"]
        == 0.0
    )


@patch("trip_planner.llm.LLM")
def test_execution_overrides(mock_llm, settings):

    create_llm(
        settings=settings,
        overrides=LLMOverrides(
            timeout=120,
            max_tokens=8192,
        ),
    )

    kwargs = mock_llm.call_args.kwargs

    assert kwargs["timeout"] == 120
    assert kwargs["max_tokens"] == 8192


def test_missing_credentials(settings):

    settings = settings.model_copy(
        update={"openai_api_key": None}
    )

    with pytest.raises(
        ValueError,
        match="API key missing",
    ):
        create_llm(settings=settings)


def test_invalid_temperature():

    with pytest.raises(ValidationError):
        LLMOverrides(temperature=3.0)


def test_disabled_provider(settings):

    with pytest.raises(NotImplementedError):
        create_llm(
            settings=settings,
            overrides=LLMOverrides(
                provider="groq",
            ),
        )


@patch("trip_planner.llm.LLM")
def test_settings_not_modified(mock_llm, settings):

    create_llm(
        settings=settings,
        overrides=LLMOverrides(
            provider="gemini",
            temperature=0.8,
        ),
    )

    assert settings.llm_provider == "openai"
    assert settings.llm_temperature == 0.2