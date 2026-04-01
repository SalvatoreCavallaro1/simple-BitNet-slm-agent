from __future__ import annotations

from pathlib import Path

from app.bitnet_loader import BitNetModel
from app.config import get_settings


def test_model_loads_and_generate_returns_string(tmp_path: Path) -> None:
    settings = get_settings().with_overrides(
        model_name="sshleifer/tiny-gpt2",
        model_dir=tmp_path / "missing-local-model",
        max_new_tokens=8,
        torch_num_threads=1,
    )

    model = BitNetModel(settings=settings)
    output = model.generate("Quantization is", max_new_tokens=8)

    assert isinstance(output, str)
    assert model.backend_name == "transformers-cpu"
    assert model.memory_footprint_mb > 0
