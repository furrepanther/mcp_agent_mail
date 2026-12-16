"""LiteLLM integration: router, caching, and cost tracking.

Centralizes LLM usage behind a minimal async helper. Providers + API keys
are configured via environment variables; configuration toggles come from
python-decouple in `config.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse, urlunsplit

import litellm
import structlog
from decouple import Config as DecoupleConfig, RepositoryEnv
from litellm.types.caching import LiteLLMCacheType

from .config import get_settings

_init_lock = asyncio.Lock()
_initialized: bool = False
_local_api_base: str | None = None
_logger = structlog.get_logger(__name__)


@dataclass(slots=True, frozen=True)
class LlmOutput:
    content: str
    model: str
    provider: str | None
    estimated_cost_usd: float | None = None


def _existing_callbacks() -> list[Any]:
    callbacks = getattr(litellm, "success_callback", []) or []
    return list(callbacks)


def _setup_callbacks() -> None:
    settings = get_settings()
    if not settings.llm.cost_logging_enabled:
        return

    def _on_success(kwargs: dict[str, Any], completion_response: Any, start_time: float, end_time: float) -> None:
        try:
            cost = float(kwargs.get("response_cost", 0.0) or 0.0)
            model = str(kwargs.get("model", ""))
            if cost > 0:
                # Prefer rich terminal output when enabled; fallback to structlog
                if settings.log_rich_enabled:
                    try:
                        import importlib as _imp
                        _rc = _imp.import_module("rich.console")
                        _rp = _imp.import_module("rich.panel")
                        _rt = _imp.import_module("rich.text")
                        Console = _rc.Console
                        Panel = _rp.Panel
                        Text = _rt.Text

                        body = Text.assemble(
                            ("model: ", "cyan"), (model, "white"), "\n",
                            ("cost: ", "cyan"), (f"${cost:.6f}", "bold green"),
                        )
                        Console().print(Panel(body, title="llm: cost", border_style="magenta"))
                    except Exception:
                        _logger.info("litellm.cost", model=model, cost_usd=cost)
                else:
                    _logger.info("litellm.cost", model=model, cost_usd=cost)
        except Exception:
            # Never let logging issues impact normal flow
            pass

    if _on_success not in _existing_callbacks():
        callbacks: list[Any] = [*_existing_callbacks(), _on_success]
        # Attribute exists on modern LiteLLM; fall back safely if absent
        with contextlib.suppress(Exception):
            litellm.success_callback = callbacks


def _validated_local_api_base() -> str:
    """Resolve and validate the loopback-only OpenAI-compatible endpoint."""
    configured = [
        (name, os.environ.get(name, "").strip())
        for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL")
    ]
    configured = [(name, value) for name, value in configured if value]
    if not configured:
        raise RuntimeError(
            "Local inference requires OPENAI_API_BASE or OPENAI_BASE_URL to point to a loopback router."
        )

    normalized: list[tuple[str, str]] = []
    for name, value in configured:
        parsed = urlparse(value)
        try:
            port = parsed.port
        except ValueError as exc:
            raise RuntimeError(f"Invalid local router port in {name}.") from exc
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or (parsed.hostname or "").lower() not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise RuntimeError(
                f"Refusing non-local or credential-bearing {name}; configure a loopback router URL without credentials."
            )
        host = (parsed.hostname or "").lower()
        if ":" in host:
            host = f"[{host}]"
        netloc = f"{host}:{port}" if port is not None else host
        normalized.append(
            (name, urlunsplit((parsed.scheme.lower(), netloc, parsed.path.rstrip("/"), "", "")))
        )

    if len({value for _, value in normalized}) > 1:
        raise RuntimeError(
            "OPENAI_API_BASE and OPENAI_BASE_URL disagree; configure one matching loopback router URL."
        )
    return normalized[0][1]


async def _ensure_initialized() -> None:
    global _initialized, _local_api_base
    if _initialized:
        return
    async with _init_lock:
        if _initialized:
            return
        settings = get_settings()

        # Bridge provider keys from .env to environment for LiteLLM
        try:
            _bridge_provider_env()
        except Exception:
            _logger.debug("litellm.env.bridge_failed")

        local_api_base = _validated_local_api_base()

        # Enable cache globally (in-memory or Redis) using LiteLLM's API
        if settings.llm.cache_enabled:
            with contextlib.suppress(Exception):
                backend = (getattr(settings.llm, "cache_backend", "local") or "local").lower()
                if backend == "redis" and getattr(settings.llm, "cache_redis_url", ""):
                    parsed = urlparse(settings.llm.cache_redis_url)
                    host = parsed.hostname or "localhost"
                    port = str(parsed.port or "6379")
                    pwd = parsed.password or None
                    try:
                        # Fast DNS sanity check to avoid noisy connection errors on placeholders
                        socket.gethostbyname(host)
                        litellm.enable_cache(
                            type=LiteLLMCacheType.REDIS,
                            host=str(host),
                            port=str(port),
                            password=pwd,
                        )
                    except Exception:
                        _logger.info("litellm.cache.redis_unavailable_fallback_local", host=host, port=port)
                        litellm.enable_cache(type=LiteLLMCacheType.LOCAL)
                else:
                    litellm.enable_cache(type=LiteLLMCacheType.LOCAL)

        _setup_callbacks()
        _local_api_base = local_api_base
        _initialized = True


def _default_model() -> str:
    """Return the configured local model, refusing an absent or external default."""
    default_model = get_settings().llm.default_model.strip()
    if not default_model:
        raise RuntimeError("LLM_DEFAULT_MODEL must name a model served by the local router.")
    if not _is_local_router_model(default_model):
        raise RuntimeError("LLM_DEFAULT_MODEL must use a local-router model, not an external provider.")
    return default_model


def _provider_prefix(model: str) -> str:
    """Return provider prefix for provider-qualified model strings."""
    if "/" in model:
        return model.split("/", 1)[0].strip().lower()
    if ":" in model:
        return model.split(":", 1)[0].strip().lower()
    return ""


def _is_local_router_model(model: str) -> bool:
    provider = _provider_prefix(model)
    if not provider:
        return True
    return provider in {"openai", "local", "local-router"}


def _choose_best_available_model(preferred: str) -> str:
    """Constrain caller requested model names to local inference models.

    This avoids provider-key driven cloud fallback paths. If a provider-qualified
    model specifies a non-local provider, we route back to the configured local
    default model so callers cannot silently switch lanes.
    """
    normalized = (preferred or "").strip()
    if not normalized:
        return _default_model()

    normalized_l = normalized.lower()
    provider = _provider_prefix(normalized_l)
    provider_disallowed = {"gpt-5-mini", "gpt5-mini", "gpt-5m", "gpt-4o-mini"}

    if not _is_local_router_model(normalized_l):
        return _default_model()

    if provider in {"openai", "local", "local-router"}:
        model_body = normalized_l
        if "/" in normalized_l:
            model_body = normalized_l.split("/", 1)[1]
        elif ":" in normalized_l:
            model_body = normalized_l.split(":", 1)[1]
        if model_body in provider_disallowed:
            return _default_model()
        return normalized

    if normalized_l in provider_disallowed:
        return _default_model()

    return normalized


def _resolve_model_alias(name: str) -> str:
    """Map known placeholder or project-specific names to concrete provider models."""
    normalized = (name or "").strip()
    if not normalized:
        return normalized
    return _choose_best_available_model(normalized)

async def complete_system_user(system: str, user: str, *, model: Optional[str] = None, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> LlmOutput:
    """Chat completion helper returning content.

    Uses direct litellm.completion() calls and keeps inference local by keeping
    model choices constrained to local-router-safe names.
    """
    await _ensure_initialized()
    settings = get_settings()
    use_model = model or settings.llm.default_model
    use_model = _resolve_model_alias(use_model)
    local_api_base = _local_api_base
    if not local_api_base:
        raise RuntimeError("Local inference endpoint was not pinned during initialization.")
    temp = settings.llm.temperature if temperature is None else float(temperature)
    mtoks = settings.llm.max_tokens if max_tokens is None else int(max_tokens)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    def _call_completion(m: str) -> Any:
        return litellm.completion(
            model=m,
            messages=messages,
            temperature=temp,
            max_tokens=mtoks,
            api_base=local_api_base,
        )

    resp: Any
    try:
        resp = await asyncio.to_thread(_call_completion, use_model)
    except Exception:
        # Never switch providers implicitly on failure. Cloud fallbacks are a policy violation.
        raise

    # Normalize content across potential shapes
    content: str
    try:
        msg = resp.choices[0].message
        content = str(msg.get("content", "")) if isinstance(msg, dict) else str(getattr(msg, "content", ""))
    except Exception:
        content = str(getattr(resp, "content", ""))

    provider = getattr(resp, "provider", None)
    model_used = getattr(resp, "model", use_model)
    return LlmOutput(content=content or "", model=str(model_used), provider=str(provider) if provider else None)


def _bridge_provider_env() -> None:
    """Populate os.environ with provider API keys from .env via decouple if missing.

    Also map common synonyms to LiteLLM's canonical env names, e.g. GEMINI_API_KEY -> GOOGLE_API_KEY,
    GROK_API_KEY -> XAI_API_KEY.
    """
    from decouple import RepositoryEmpty

    # Gracefully handle missing .env file (e.g., in CI/tests)
    try:
        cfg = DecoupleConfig(RepositoryEnv(".env"))
    except FileNotFoundError:
        cfg = DecoupleConfig(RepositoryEmpty())

    def _get_from_any(*keys: str) -> str:
        for k in keys:
            v = os.environ.get(k)
            if v:
                return v
        for k in keys:
            try:
                v = cfg(k, default="")
            except Exception:
                v = ""
            if v:
                return v
        return ""

    # Canonical targets with possible synonyms
    mappings: list[tuple[str, tuple[str, ...]]] = [
        ("OPENAI_API_KEY", ("OPENAI_API_KEY",)),
        ("ANTHROPIC_API_KEY", ("ANTHROPIC_API_KEY",)),
        ("GROQ_API_KEY", ("GROQ_API_KEY",)),
        ("XAI_API_KEY", ("XAI_API_KEY", "GROK_API_KEY")),
        ("GOOGLE_API_KEY", ("GOOGLE_API_KEY", "GEMINI_API_KEY")),
        ("OPENROUTER_API_KEY", ("OPENROUTER_API_KEY",)),
        ("DEEPSEEK_API_KEY", ("DEEPSEEK_API_KEY",)),
    ]

    for canonical, aliases in mappings:
        if not os.environ.get(canonical):
            val = _get_from_any(*aliases)
            if val:
                os.environ[canonical] = val

