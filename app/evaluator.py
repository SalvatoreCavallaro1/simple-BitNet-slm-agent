from __future__ import annotations


def evaluate_response(response: str, latency_ms: float) -> tuple[dict[str, float | int], str]:
    word_count = len(response.split())
    char_count = len(response)
    quality_flag = "ok" if word_count >= 5 else "thin"

    metrics: dict[str, float | int] = {
        "word_count": word_count,
        "char_count": char_count,
        "latency_ms": round(latency_ms, 2),
    }
    return metrics, quality_flag
