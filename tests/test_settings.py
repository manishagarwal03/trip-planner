import pytest

from pydantic import ValidationError

from trip_planner.config.settings import (
    Settings,
    get_settings,
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):

    variables = [
        "APP_NAME",
        "APP_ENV",
        "LOG_LEVEL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "LLM_TIMEOUT",
        "LLM_MAX_TOKENS",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ]

    for variable in variables:
        monkeypatch.delenv(variable, raising=False)

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.app_name == "trip-planner"
    assert settings.app_env == "development"
    assert settings.llm_provider == "openai"
    assert settings.llm_temperature == 0.2
    assert settings.llm_timeout == 60


def test_environment_override(monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_TIMEOUT", "120")

    settings = Settings(_env_file=None)

    assert settings.llm_temperature == 0.7
    assert settings.llm_timeout == 120


def test_constructor_precedence(monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")

    settings = Settings(
        _env_file=None,
        llm_temperature=0.4,
    )

    assert settings.llm_temperature == 0.4


def test_dotenv_loading(tmp_path):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_TEMPERATURE=0.6\n"
        "LLM_TIMEOUT=90\n"
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_temperature == 0.6
    assert settings.llm_timeout == 90


def test_invalid_provider():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_provider="unknown",
        )


@pytest.mark.parametrize(
    "temperature",
    [-0.1, 2.1],
)
def test_invalid_temperature(temperature):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_temperature=temperature,
        )


def test_invalid_timeout():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_timeout=0,
        )


def test_missing_api_key():
    settings = Settings(_env_file=None)

    with pytest.raises(ValueError, match="API key missing"):
        settings.get_api_key("openai")


def test_api_key_retrieval():
    settings = Settings(
        _env_file=None,
        openai_api_key="test-secret",
    )

    assert (
        settings.get_api_key("openai")
        == "test-secret"
    )


def test_api_key_masking():
    settings = Settings(
        _env_file=None,
        openai_api_key="test-secret",
    )

    assert "test-secret" not in repr(settings)


def test_unsupported_provider():
    settings = Settings(_env_file=None)

    with pytest.raises(
        ValueError,
        match="Unsupported provider",
    ):
        settings.get_api_key("unknown")


def test_immutable_settings():
    settings = Settings(_env_file=None)

    with pytest.raises(ValidationError):
        settings.llm_temperature = 0.9


def test_cached_settings():
    assert get_settings() is get_settings()