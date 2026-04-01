from __future__ import annotations

from app.config import get_settings


def test_langfuse_base_url_alias_is_supported(monkeypatch: object) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "1")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.test")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.langfuse_host == "https://langfuse.example.test"
