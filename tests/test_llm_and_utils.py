from __future__ import annotations

import contextlib

import pytest

from mcp_agent_mail import config as _config
from mcp_agent_mail import llm as _llm
from mcp_agent_mail.llm import (
    _bridge_provider_env,
    _existing_callbacks,
    _validated_local_api_base,
    complete_system_user,
)
from mcp_agent_mail.utils import generate_agent_name, sanitize_agent_name, slugify


def test_llm_callbacks_and_env_bridge():
    cb = _existing_callbacks()
    assert isinstance(cb, list)
    _bridge_provider_env()


def test_utils_functions_basic():
    assert slugify(" My Project ") == "my-project"
    assert sanitize_agent_name(" A!@#gent 123 ") == "Agent123"
    assert sanitize_agent_name(" Blue-Lake! ") == "BlueLake"
    assert sanitize_agent_name("@@@") is None
    name = generate_agent_name()
    assert isinstance(name, str) and len(name) > 0


def test_bridge_provider_env_populates_from_env(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-123")
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    _bridge_provider_env()
    import os

    assert os.environ.get("GOOGLE_API_KEY") == "gem-123"


@pytest.mark.parametrize(
    "environment",
    [
        {"OPENAI_API_BASE": "https://api.openai.com/v1"},
        {"OPENAI_API_BASE": "http://user:secret@127.0.0.1:11888/v1"},
        {"OPENAI_API_BASE": "http://127.0.0.1:11888/v1?token=secret"},
        {
            "OPENAI_API_BASE": "http://127.0.0.1:11888/v1",
            "OPENAI_BASE_URL": "http://127.0.0.1:11889/v1",
        },
        {"OPENAI_API_BASE": "http://127.0.0.1:99999/v1"},
    ],
)
def test_local_router_base_rejects_remote_ambiguous_or_credential_urls(monkeypatch, environment):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError) as exc_info:
        _validated_local_api_base()

    assert "secret" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_complete_system_user_pins_local_router_base(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "local-inference-11888")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:11888/v1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(_llm, "_initialized", False)
    monkeypatch.setattr(_llm, "_local_api_base", None)
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()

    import litellm as ll

    class _Resp:
        model = "dummy"
        provider = None

        class _Choice:
            def __init__(self):
                self.message = {"content": "hello"}

        def __init__(self):
            self.choices = [self._Choice()]

    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _Resp()

    monkeypatch.setattr(ll, "completion", fake_completion, raising=False)

    await _llm._ensure_initialized()
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    out = await complete_system_user("sys", "user")
    assert out.model
    assert calls[0]["api_base"] == "http://127.0.0.1:11888/v1"
    assert calls[0]["model"] == "local-inference-11888"


@pytest.mark.asyncio
async def test_complete_system_user_refuses_missing_local_router(monkeypatch):
    import litellm as ll

    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "local-inference-11888")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(_llm, "_initialized", False)
    monkeypatch.setattr(_llm, "_local_api_base", None)
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    calls = []
    monkeypatch.setattr(ll, "completion", lambda **kwargs: calls.append(kwargs))

    with pytest.raises(RuntimeError, match="Local inference requires"):
        await complete_system_user("sys", "user")

    assert calls == []


@pytest.mark.asyncio
async def test_external_default_model_is_rejected_before_completion(monkeypatch):
    import litellm as ll

    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "anthropic/claude-example")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:11888/v1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(_llm, "_initialized", False)
    monkeypatch.setattr(_llm, "_local_api_base", None)
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    calls = []
    monkeypatch.setattr(ll, "completion", lambda **kwargs: calls.append(kwargs))

    with pytest.raises(RuntimeError, match="LLM_DEFAULT_MODEL must use a local-router model"):
        await complete_system_user("sys", "user")

    assert calls == []


@pytest.mark.asyncio
async def test_external_request_with_missing_default_model_fails_closed(monkeypatch):
    import litellm as ll

    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:11888/v1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(_llm, "_initialized", False)
    monkeypatch.setattr(_llm, "_local_api_base", None)
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    calls = []
    monkeypatch.setattr(ll, "completion", lambda **kwargs: calls.append(kwargs))

    with pytest.raises(RuntimeError, match="LLM_DEFAULT_MODEL must name a model"):
        await complete_system_user("sys", "user", model="anthropic/claude-example")

    assert calls == []


@pytest.mark.asyncio
async def test_local_completion_failure_does_not_try_another_provider(monkeypatch):
    import litellm as ll

    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "local-inference-11888")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:11888/v1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-key")
    monkeypatch.setattr(_llm, "_initialized", False)
    monkeypatch.setattr(_llm, "_local_api_base", None)
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    calls = []

    def fail_local(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("local router unavailable")

    monkeypatch.setattr(ll, "completion", fail_local)

    with pytest.raises(RuntimeError, match="local router unavailable"):
        await complete_system_user("sys", "user")

    assert len(calls) == 1
    assert calls[0]["model"] == "local-inference-11888"
    assert calls[0]["api_base"] == "http://127.0.0.1:11888/v1"

