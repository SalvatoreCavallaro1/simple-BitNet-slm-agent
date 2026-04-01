from __future__ import annotations

import re
from time import perf_counter
from typing import Any

from .bitnet_loader import BitNetModel, get_model
from .config import get_settings
from .logging_config import get_logger

logger = get_logger(__name__)


def normalize_prompt(prompt: str) -> str:
    stripped = prompt.strip()
    if not stripped:
        raise ValueError("Prompt must not be empty.")

    normalized_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in stripped.splitlines()]
    return "\n".join(line for line in normalized_lines if line)


def run_inference(
    prompt: str,
    model: BitNetModel | None = None,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    normalized_prompt = normalize_prompt(prompt)
    active_model = model or get_model()
    generation_limit = max_new_tokens or settings.max_new_tokens

    logger.info(
        "Starting inference; CPU generation may take minutes for this model",
        extra={
            "node": "model",
            "model_name": active_model.model_name,
            "backend": active_model.backend_name,
            "max_new_tokens": generation_limit,
            "memory_usage_mb": round(active_model.memory_footprint_mb, 2),
        },
    )
    started_at = perf_counter()
    try:
        response = active_model.generate(normalized_prompt, max_new_tokens=generation_limit)
    except Exception as exc:
        latency_ms = (perf_counter() - started_at) * 1000
        logger.exception(
            "Inference failed",
            extra={
                "node": "model",
                "latency_ms": round(latency_ms, 2),
                "memory_usage_mb": round(active_model.memory_footprint_mb, 2),
                "model_name": active_model.model_name,
                "backend": active_model.backend_name,
            },
        )
        raise RuntimeError(f"Local inference failed: {exc}") from exc

    latency_ms = (perf_counter() - started_at) * 1000
    warning = _build_generation_warning(response=response, max_new_tokens=generation_limit)
    result = {
        "prompt": normalized_prompt,
        "response": response,
        "latency_ms": round(latency_ms, 2),
        "model_name": active_model.model_name,
        "backend": active_model.backend_name,
        "memory_usage_mb": round(active_model.memory_footprint_mb, 2),
        "temperature": 0.0,
        "max_new_tokens": generation_limit,
    }
    if warning is not None:
        result["warning"] = warning

    logger.info(
        "Inference completed",
        extra={
            "node": "model",
            "latency_ms": result["latency_ms"],
            "memory_usage_mb": result["memory_usage_mb"],
            "model_name": result["model_name"],
            "backend": result["backend"],
        },
    )
    return result


def _build_generation_warning(response: str, max_new_tokens: int) -> str | None:
    stripped = response.strip()
    if stripped.startswith("<think>") and "</think>" not in stripped:
        return (
            "Generation ended inside the reasoning block. "
            f"Increase max_new_tokens above {max_new_tokens}; 64 or the default 128 is recommended for this model."
        )
    return None
