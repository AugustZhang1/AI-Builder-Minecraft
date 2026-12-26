"""Settings that players change in chat, kept in config.SETTINGS_FILE; the defaults are in config.py."""
from __future__ import annotations

import json
from typing import Any

from . import config

PROVIDER_NAMES = {"claude": "Claude", "gemini": "Gemini"}


def load_settings() -> dict[str, Any]:
    """Reads config.SETTINGS_FILE ({"provider": ..., "animate": ...}); missing or invalid -> {}."""
    try:
        data = json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_setting(key: str, value: Any) -> None:
    """Sets one key in config.SETTINGS_FILE, keeping the others."""
    data = load_settings()
    data[key] = value
    config.SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SETTINGS_FILE.write_text(json.dumps(data), encoding="utf-8")


def get_provider() -> str:
    """Returns the configured AI provider ('claude' or 'gemini'); unknown or missing -> 'claude'."""
    provider = load_settings().get("provider")
    if isinstance(provider, str) and provider.lower() in PROVIDER_NAMES:
        return provider.lower()
    return "claude"


def _switch(key: str, default: bool) -> bool:
    value = load_settings().get(key)
    return value if isinstance(value, bool) else default


def get_animate() -> bool:
    """Whether !place uses the builder crew animation (!designanim)."""
    return _switch("animate", config.ANIMATE)


def get_review() -> bool:
    """Whether !design checks a preview of its build once (!designreview)."""
    return _switch("review", config.REVIEW)


def get_best() -> bool:
    """Whether !design makes two designs and keeps the better one (!designbest)."""
    return _switch("best", config.BEST)


def get_statue_check() -> bool:
    """Whether !statue checks colours and shape against a picture (!statuecheck)."""
    return _switch("statue_check", config.STATUE_CHECK)
