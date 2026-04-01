from __future__ import annotations

from app.bitnet_loader import TransformersBackend, _apply_chat_template, _postprocess_response
from app.config import get_settings


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        self.calls.append({"messages": messages, **kwargs})
        if kwargs.get("enable_thinking") is False:
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return "formatted-prompt"


def test_apply_chat_template_disables_thinking_by_default() -> None:
    tokenizer = FakeTokenizer()
    settings = get_settings().with_overrides(enable_thinking=False)

    result = _apply_chat_template(tokenizer, "Explain quantization", settings)

    assert result == "formatted-prompt"
    assert tokenizer.calls[0]["messages"][0]["role"] == "system"
    assert tokenizer.calls[0]["enable_thinking"] is False
    assert tokenizer.calls[1]["enable_thinking"] is True


def test_postprocess_response_strips_completed_thinking_block() -> None:
    text = "<think>\nReasoning\n</think>\n\nQuantization reduces memory usage."

    assert _postprocess_response(text) == "Quantization reduces memory usage."


def test_transformers_backend_uses_configured_loader_flags(monkeypatch: object, tmp_path: Path) -> None:
    calls: dict[str, dict[str, object]] = {}

    class FakeTokenizer:
        pad_token = None
        eos_token = "</s>"

    class FakeModel:
        def to(self, device: str) -> "FakeModel":
            calls["device"] = {"device": device}
            return self

        def eval(self) -> None:
            calls["eval"] = {"called": True}

    def fake_tokenizer_from_pretrained(source: str, **kwargs: object) -> FakeTokenizer:
        calls["tokenizer"] = {"source": source, **kwargs}
        return FakeTokenizer()

    def fake_model_from_pretrained(*, pretrained_model_name_or_path: str, **kwargs: object) -> FakeModel:
        calls["model"] = {"source": pretrained_model_name_or_path, **kwargs}
        return FakeModel()

    monkeypatch.setattr("app.bitnet_loader.AutoTokenizer.from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr("app.bitnet_loader.AutoModelForCausalLM.from_pretrained", fake_model_from_pretrained)
    monkeypatch.setattr("app.bitnet_loader._configure_torch_runtime", lambda settings: None)
    monkeypatch.setattr("app.bitnet_loader._disable_generation_compile", lambda model: None)
    monkeypatch.setattr("app.bitnet_loader._calculate_model_memory_mb", lambda model: 42.0)

    local_model_dir = tmp_path / "bitnet"
    local_model_dir.mkdir()
    settings = get_settings().with_overrides(
        model_name="1bitLLM/bitnet_b1_58-large",
        model_dir=local_model_dir,
        model_trust_remote_code=True,
        model_use_fast_tokenizer=False,
    )

    backend = TransformersBackend(settings=settings)
    backend.load()

    assert calls["tokenizer"]["trust_remote_code"] is True
    assert calls["tokenizer"]["use_fast"] is False
    assert calls["tokenizer"]["local_files_only"] is True
    assert calls["model"]["trust_remote_code"] is True
    assert calls["model"]["local_files_only"] is True
    assert backend.memory_usage_mb == 42.0
