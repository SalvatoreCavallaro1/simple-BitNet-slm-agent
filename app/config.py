from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser().resolve()


def _optional_path(name: str) -> Path | None:
    value = os.getenv(name)
    if not value:
        return None
    return Path(value).expanduser().resolve()


def _default_threads() -> int:
    cpu_count = os.cpu_count() or 4
    return min(max(cpu_count, 1), 8)


@dataclass(slots=True, frozen=True)
class Settings:
    model_name: str = field(default_factory=lambda: _env_str("MODEL_NAME", "1bitLLM/bitnet_b1_58-large"))
    model_dir: Path = field(default_factory=lambda: _env_path("MODEL_DIR", "models/1bitLLM__bitnet_b1_58-large"))
    model_trust_remote_code: bool = field(default_factory=lambda: _env_bool("MODEL_TRUST_REMOTE_CODE", True))
    model_use_fast_tokenizer: bool = field(default_factory=lambda: _env_bool("MODEL_USE_FAST_TOKENIZER", False))
    max_new_tokens: int = field(default_factory=lambda: _env_int("MAX_NEW_TOKENS", 128))
    device: str = field(default_factory=lambda: "cpu")
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())
    torch_num_threads: int = field(default_factory=lambda: _env_int("TORCH_NUM_THREADS", _default_threads()))
    torch_compile_disable: bool = field(default_factory=lambda: _env_bool("TORCH_COMPILE_DISABLE", True))
    enable_thinking: bool = field(default_factory=lambda: _env_bool("ENABLE_THINKING", False))
    langfuse_enabled: bool = field(default_factory=lambda: _env_bool("LANGFUSE_ENABLED", True))
    langfuse_public_key: str | None = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY") or None)
    langfuse_secret_key: str | None = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY") or None)
    langfuse_host: str | None = field(
        default_factory=lambda: os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or None
    )
    bitnet_runtime_repo: Path | None = field(default_factory=lambda: _optional_path("BITNET_RUNTIME_REPO"))
    bitnet_runtime_script: str = field(default_factory=lambda: _env_str("BITNET_RUNTIME_SCRIPT", "run_inference.py"))
    bitnet_runtime_model: Path | None = field(default_factory=lambda: _optional_path("BITNET_RUNTIME_MODEL"))
    bitnet_runtime_threads: int = field(default_factory=lambda: _env_int("BITNET_RUNTIME_THREADS", _default_threads()))
    api_host: str = field(default_factory=lambda: _env_str("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))

    @property
    def model_source(self) -> str:
        return str(self.model_dir) if self.model_dir.exists() else self.model_name

    @property
    def local_files_only(self) -> bool:
        return self.model_dir.exists()

    @property
    def model_display_name(self) -> str:
        return self.model_name.rsplit("/", maxsplit=1)[-1]

    @property
    def bitnet_runtime_script_path(self) -> Path | None:
        if self.bitnet_runtime_repo is None:
            return None
        return (self.bitnet_runtime_repo / self.bitnet_runtime_script).resolve()

    def with_overrides(self, **overrides: object) -> "Settings":
        return replace(self, **overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
