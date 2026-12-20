import json
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from app.config import Settings
from tests.fakes import make_settings

ENV_EXAMPLE = Path(__file__).parents[2] / ".env.example"
# Depend on the chosen models and provider, so the example may differ from the code's defaults.
MODEL_SPECIFIC = {"chat_reasoning_effort", "reranker_enabled", "reranker_model"}


def test_tenant_keys_are_parsed_from_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENANT_API_KEYS", '{"key-x": "tenant-x"}')
    fields = make_settings().model_dump(exclude={"tenant_api_keys"})
    settings = Settings(_env_file=None, **fields)
    assert [key.get_secret_value() for key in settings.tenant_api_keys] == ["key-x"]
    assert list(settings.tenant_api_keys.values()) == ["tenant-x"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"tenant_api_keys": {}},
        {"tenant_api_keys": {"": "tenant-a"}},
        {"tenant_api_keys": {"key": " "}},
        {"openrouter_api_key": ""},
        {"reranker_enabled": True, "reranker_model": ""},
        {"embedding_dimensions": 0},
        {"search_min_vector_score": 1.5},
        {"chunk_size": 100, "chunk_overlap": 50},
        {"search_default_limit": 51, "search_max_limit": 50},
    ],
)
def test_invalid_settings_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        make_settings(**overrides)


def test_secrets_never_appear_in_repr_or_errors() -> None:
    assert "key-a" not in repr(make_settings())
    with pytest.raises(ValidationError) as caught:
        make_settings(tenant_api_keys={"super-secret": ""})
    assert "super-secret" not in repr(make_settings(openrouter_api_key="super-secret"))
    assert "input_value" not in str(caught.value)


def test_env_example_lists_every_setting_with_its_default() -> None:
    example = dotenv_values(ENV_EXAMPLE)
    assert {name.lower() for name in example} == set(Settings.model_fields)

    example["OPENROUTER_API_KEY"] = "filled-in"
    settings = Settings(_env_file=None, **_parsed(example))
    for name, field in Settings.model_fields.items():
        if not field.is_required() and name not in MODEL_SPECIFIC:
            assert getattr(settings, name) == field.default, name


def _parsed(example: dict[str, str | None]) -> dict[str, object]:
    values: dict[str, object] = {name.lower(): value for name, value in example.items()}
    values["tenant_api_keys"] = json.loads(example["TENANT_API_KEYS"] or "")
    return values
