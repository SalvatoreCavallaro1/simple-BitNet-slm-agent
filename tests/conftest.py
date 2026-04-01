from __future__ import annotations

import pytest

from app.config import get_settings
from app.langfuse_instrumentation import get_langfuse_instrumentation


@pytest.fixture(autouse=True)
def disable_langfuse_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "0")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    get_settings.cache_clear()
    get_langfuse_instrumentation.cache_clear()
    yield
    get_settings.cache_clear()
    get_langfuse_instrumentation.cache_clear()
