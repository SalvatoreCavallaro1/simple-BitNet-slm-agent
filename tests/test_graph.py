from __future__ import annotations

from typing import Any

from app.graph import run_graph


def test_graph_returns_expected_keys(monkeypatch: Any) -> None:
    def fake_run_inference(prompt: str, model: object | None = None, max_new_tokens: int | None = None) -> dict[str, Any]:
        assert prompt == "Explain quantization"
        assert max_new_tokens == 64
        return {
            "prompt": prompt,
            "response": "Quantization reduces the number of bits used to store model weights.",
            "latency_ms": 12.5,
            "model_name": "Qwen3-8B-BitNet",
            "backend": "transformers-cpu",
            "memory_usage_mb": 1234.56,
            "temperature": 0.0,
            "max_new_tokens": 64,
            "warning": None,
        }

    monkeypatch.setattr("app.graph.run_inference", fake_run_inference)

    result = run_graph("  Explain   quantization  ", max_new_tokens=64)

    assert result["input"] == "Explain quantization"
    assert result["model"] == "Qwen3-8B-BitNet"
    assert result["response"]
    assert result["quality_flag"] in {"ok", "thin"}
    assert set(result["metrics"]) == {"word_count", "char_count", "latency_ms"}
    assert result["backend"] == "transformers-cpu"
    assert result["memory_usage_mb"] == 1234.56
