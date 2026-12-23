"""Pydantic AI integration helpers for Zils decision models.

Keeps `pydantic-ai` strictly optional: importing this module requires no extra
dependencies, while calling `zils_decision_profile()`, `zils_provider()`, or
`zils_decision_model()` imports Pydantic AI's native System One classes lazily.

Zils serves the System One wire contract at `<base_url>/v1/systemone` with up to
255 Choice options, 10 Score levels, zero automatic retries, and no redirects.
"""

from __future__ import annotations

from typing import Any

import httpx

from ._config import DEFAULT_BASE_URL, client_config, setting, validate_url

ZILS_MAX_CHOICE_OPTIONS = 255
ZILS_MAX_SCORE_LEVELS = 10

_INSTALL_HINT = (
    "Install Pydantic AI to use Zils Pydantic AI helpers: "
    '`pip install "pydantic-ai>=1.0"` (or `pip install "zils-sdk[pydantic-ai]"`).'
)


def zils_system_one_base_url(base_url: str | None = None) -> str:
    """Return Zils's validated `/v1` System One base URL for Pydantic AI."""
    url = validate_url(setting(base_url, "ZILS_BASE_URL", DEFAULT_BASE_URL))
    return url if url.endswith("/v1") else f"{url}/v1"


def zils_http_client(*, timeout: float = 60.0) -> httpx.AsyncClient:
    """Create a non-redirecting AsyncClient suitable for paid Zils requests."""
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    return httpx.AsyncClient(timeout=timeout, follow_redirects=False)


def zils_decision_profile(**overrides: Any) -> Any:
    """Build a `DecisionModelProfile` matching Zils's hard option/level caps."""
    try:
        from pydantic_ai.profiles.decision import DecisionModelProfile
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    kwargs: dict[str, Any] = {
        "decision_max_choice_options": ZILS_MAX_CHOICE_OPTIONS,
        "decision_max_score_levels": ZILS_MAX_SCORE_LEVELS,
    }
    kwargs.update(overrides)
    if kwargs["decision_max_choice_options"] > ZILS_MAX_CHOICE_OPTIONS:
        raise ValueError(f"Zils supports at most {ZILS_MAX_CHOICE_OPTIONS} choice options.")
    if kwargs["decision_max_score_levels"] > ZILS_MAX_SCORE_LEVELS:
        raise ValueError(f"Zils supports at most {ZILS_MAX_SCORE_LEVELS} score levels.")
    return DecisionModelProfile(**kwargs)


def zils_provider(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
) -> Any:
    """Build a Pydantic AI `SystemOneProvider` configured for Zils."""
    try:
        from pydantic_ai.providers.system_one import SystemOneProvider
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    cfg = client_config(api_key, base_url, None)
    url = zils_system_one_base_url(cfg["base_url"])
    client = http_client if http_client is not None else zils_http_client(timeout=timeout)
    return SystemOneProvider(base_url=url, api_key=cfg["api_key"], http_client=client)


def zils_decision_model(
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
    profile: Any | None = None,
    **profile_overrides: Any,
) -> Any:
    """Build a Pydantic AI `SystemOneModel` backed by Zils.

    Accepts `zils-shared`, hosted primitives (`zils-approve`, `zils-verify`,
    `zils-commit`), or any custom adapter ID owned by your account.
    """
    try:
        from pydantic_ai.models.system_one import SystemOneModel
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    cfg = client_config(api_key, base_url, model)
    provider = zils_provider(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        http_client=http_client,
        timeout=timeout,
    )
    eff_profile = profile if profile is not None else zils_decision_profile(**profile_overrides)
    return SystemOneModel(cfg["model"], provider=provider, profile=eff_profile)


__all__ = [
    "ZILS_MAX_CHOICE_OPTIONS",
    "ZILS_MAX_SCORE_LEVELS",
    "zils_decision_model",
    "zils_decision_profile",
    "zils_http_client",
    "zils_provider",
    "zils_system_one_base_url",
]
