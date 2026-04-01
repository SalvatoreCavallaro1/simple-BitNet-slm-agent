from __future__ import annotations

from .config import get_settings
from .graph import run_graph
from .logging_config import configure_logging


def run_prompt(prompt: str, max_new_tokens: int | None = None) -> dict[str, object]:
    settings = get_settings()
    configure_logging(settings.log_level)
    return run_graph(prompt=prompt, max_new_tokens=max_new_tokens)
