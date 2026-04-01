from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.generation import GenerationMixin

from .config import Settings, get_settings
from .logging_config import get_logger

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = get_logger(__name__)


class GenerationBackend(Protocol):
    name: str
    memory_usage_mb: float

    def load(self) -> None: ...

    def generate(self, prompt: str, max_new_tokens: int) -> str: ...


@dataclass(slots=True)
class TransformersBackend:
    settings: Settings
    name: str = "transformers-cpu"
    memory_usage_mb: float = 0.0
    tokenizer: object | None = None
    model: object | None = None
    use_generation_cache: bool = True

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        _configure_torch_runtime(self.settings)
        source = self.settings.model_source
        source_path = Path(source) if self.settings.local_files_only else None
        tokenizer_class = _get_local_custom_tokenizer_class(source_path) if source_path is not None else None
        model_class = _get_local_custom_model_class(source_path) if source_path is not None else None
        model_class = _patch_custom_model_class(model_class)
        model_config = _get_local_custom_model_config(source_path) if source_path is not None else None
        self.use_generation_cache = model_class is None

        if tokenizer_class is not None:
            tokenizer = tokenizer_class.from_pretrained(
                source,
                local_files_only=self.settings.local_files_only,
                use_fast=self.settings.model_use_fast_tokenizer,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                source,
                local_files_only=self.settings.local_files_only,
                use_fast=self.settings.model_use_fast_tokenizer,
                trust_remote_code=self.settings.model_trust_remote_code,
            )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        base_kwargs = {
            "pretrained_model_name_or_path": source,
            "local_files_only": self.settings.local_files_only,
            "low_cpu_mem_usage": True,
            "device_map": None,
        }

        model = None
        last_error: Exception | None = None
        for torch_dtype in ("auto", torch.float32):
            try:
                if model_class is not None:
                    config = _normalize_custom_model_config(model_config)
                    model = model_class.from_pretrained(
                        config=config,
                        torch_dtype=torch_dtype,
                        **base_kwargs,
                    )
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        torch_dtype=torch_dtype,
                        trust_remote_code=self.settings.model_trust_remote_code,
                        **base_kwargs,
                    )
                break
            except Exception as exc:  # pragma: no cover - fallback path depends on torch/model combo
                last_error = exc

        if model is None:
            raise RuntimeError(f"Unable to load model {source!r} on CPU.") from last_error

        model.to(self.settings.device)
        model.eval()
        _disable_generation_compile(model)

        self.tokenizer = tokenizer
        self.model = model
        self.memory_usage_mb = _calculate_model_memory_mb(model)

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        self.load()
        assert self.tokenizer is not None
        assert self.model is not None
        _configure_torch_runtime(self.settings)

        formatted_prompt = _apply_chat_template(self.tokenizer, prompt, self.settings)
        tokenized = _tokenize_for_cpu(self.tokenizer, formatted_prompt)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **tokenized,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=self.use_generation_cache,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        prompt_tokens = tokenized["input_ids"].shape[1]
        generated_tokens = output_ids[0][prompt_tokens:]
        response = _postprocess_response(self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip())

        if response:
            return response

        fallback = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return _postprocess_response(fallback.replace(formatted_prompt, "", 1).strip())


@dataclass(slots=True)
class BitNetRuntimeBackend:
    settings: Settings
    name: str = "bitnet-runtime"
    memory_usage_mb: float = 0.0

    def __post_init__(self) -> None:
        if self.settings.bitnet_runtime_model is None or self.settings.bitnet_runtime_script_path is None:
            raise RuntimeError("BitNet runtime backend requires BITNET_RUNTIME_MODEL and BITNET_RUNTIME_REPO.")
        self.memory_usage_mb = _file_size_mb(self.settings.bitnet_runtime_model)

    def load(self) -> None:
        script_path = self.settings.bitnet_runtime_script_path
        if script_path is None or not script_path.exists():
            raise FileNotFoundError("Configured BitNet runtime script was not found.")
        if self.settings.bitnet_runtime_model is None or not self.settings.bitnet_runtime_model.exists():
            raise FileNotFoundError("Configured BitNet runtime model was not found.")

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        self.load()
        assert self.settings.bitnet_runtime_model is not None
        assert self.settings.bitnet_runtime_repo is not None
        assert self.settings.bitnet_runtime_script_path is not None

        command = [
            sys.executable,
            str(self.settings.bitnet_runtime_script_path),
            "-m",
            str(self.settings.bitnet_runtime_model),
            "-p",
            prompt,
            "-n",
            str(max_new_tokens),
            "-t",
            str(max(1, self.settings.bitnet_runtime_threads)),
            "-temp",
            "0",
            "-cnv",
        ]

        completed = subprocess.run(
            command,
            cwd=str(self.settings.bitnet_runtime_repo),
            capture_output=True,
            text=True,
            check=False,
        )

        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            raise RuntimeError(f"BitNet runtime inference failed: {stderr or 'unknown error'}")

        return _extract_runtime_response(completed.stdout, prompt)


class BitNetModel:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.model_display_name
        self._backend: GenerationBackend = self._create_backend()
        self._backend.load()
        self.backend_name = self._backend.name
        self.memory_footprint_mb = self._backend.memory_usage_mb

        logger.info(
            "Model loaded",
            extra={
                "model_name": self.model_name,
                "backend": self.backend_name,
                "memory_usage_mb": round(self.memory_footprint_mb, 2),
            },
        )

    def _create_backend(self) -> GenerationBackend:
        if _bitnet_runtime_available(self.settings):
            return BitNetRuntimeBackend(self.settings)
        return TransformersBackend(self.settings)

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        return self._backend.generate(prompt, max_new_tokens=max_new_tokens)


_MODEL_CACHE: BitNetModel | None = None


def get_model(settings: Settings | None = None, force_reload: bool = False) -> BitNetModel:
    global _MODEL_CACHE

    if force_reload or _MODEL_CACHE is None:
        _MODEL_CACHE = BitNetModel(settings=settings)
    return _MODEL_CACHE


def _bitnet_runtime_available(settings: Settings) -> bool:
    return bool(
        settings.bitnet_runtime_repo
        and settings.bitnet_runtime_script_path
        and settings.bitnet_runtime_script_path.exists()
        and settings.bitnet_runtime_model
        and settings.bitnet_runtime_model.exists()
    )


def _apply_chat_template(tokenizer: object, prompt: str, settings: Settings) -> str:
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_chat_template):
        messages: list[dict[str, str]] = []
        if not settings.enable_thinking:
            messages.append(
                {
                    "role": "system",
                    "content": "Answer directly and concisely. Do not output chain-of-thought or <think> tags.",
                }
            )
        messages.append({"role": "user", "content": prompt})

        rendered = _render_chat_template(
            apply_chat_template,
            messages,
            enable_thinking=settings.enable_thinking,
        )
        if rendered is None:
            return prompt

        # Some Qwen3 templates emit an empty <think> scaffold when thinking is disabled.
        # Prefer the variant without that scaffold so short generations return final text.
        if not settings.enable_thinking and _has_empty_thinking_scaffold(rendered):
            alternate = _render_chat_template(
                apply_chat_template,
                messages,
                enable_thinking=True,
            )
            if alternate and not _has_empty_thinking_scaffold(alternate):
                return alternate

        return rendered
    return prompt


def _tokenize_for_cpu(tokenizer: object, prompt: str) -> dict[str, torch.Tensor]:
    kwargs: dict[str, object] = {"return_tensors": "pt"}
    model_max_length = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max_length, int) and 0 < model_max_length < 1_000_000:
        kwargs["truncation"] = True
        kwargs["max_length"] = min(model_max_length, 4096)

    encoded = tokenizer(prompt, **kwargs)
    return {key: value.to("cpu") for key, value in encoded.items()}


def _calculate_model_memory_mb(model: object) -> float:
    get_memory_footprint = getattr(model, "get_memory_footprint", None)
    if callable(get_memory_footprint):
        try:
            footprint_bytes = float(get_memory_footprint())
            return round(footprint_bytes / (1024 * 1024), 2)
        except Exception:  # pragma: no cover - model-specific fallback
            pass

    total_bytes = 0
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        for parameter in model.parameters():
            total_bytes += parameter.nelement() * parameter.element_size()

    buffers = getattr(model, "buffers", None)
    if callable(buffers):
        for buffer in model.buffers():
            total_bytes += buffer.nelement() * buffer.element_size()

    return round(total_bytes / (1024 * 1024), 2)


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 2)


def _extract_runtime_response(stdout: str, prompt: str) -> str:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    cleaned_lines = [
        line
        for line in lines
        if not line.lower().startswith(("main:", "load_", "sampling:", "system_info", "build:"))
    ]
    combined = "\n".join(cleaned_lines or lines).strip()

    if prompt in combined:
        combined = combined.split(prompt, maxsplit=1)[-1].strip()

    return combined


def _postprocess_response(text: str) -> str:
    cleaned = text.strip()

    if cleaned.startswith("<think>") and "</think>" in cleaned:
        cleaned = cleaned.split("</think>", maxsplit=1)[-1].strip()

    return cleaned


def _render_chat_template(
    apply_chat_template: object,
    messages: list[dict[str, str]],
    enable_thinking: bool,
) -> str | None:
    try:
        return apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        try:
            return apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except ValueError:
            return None
    except ValueError:
        return None


def _has_empty_thinking_scaffold(text: str) -> bool:
    normalized = text.replace("\r\n", "\n")
    return normalized.rstrip().endswith("<think>\n\n</think>")


def _configure_torch_runtime(settings: Settings) -> None:
    torch.set_num_threads(max(1, settings.torch_num_threads))

    if not settings.torch_compile_disable:
        return

    os.environ["TORCH_COMPILE_DISABLE"] = "1"

    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None:
        config = getattr(dynamo, "config", None)
        if config is not None and hasattr(config, "disable"):
            config.disable = True

    compiler = getattr(torch, "compiler", None)
    set_stance = getattr(compiler, "set_stance", None)
    if callable(set_stance):
        try:
            set_stance("force_eager")
        except Exception:
            pass


def _disable_generation_compile(model: object) -> None:
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None and hasattr(generation_config, "disable_compile"):
        generation_config.disable_compile = True


def _apply_transformers_compat_shims() -> None:
    from transformers.cache_utils import DynamicCache
    from transformers import utils as transformers_utils

    if not hasattr(transformers_utils, "is_flash_attn_greater_or_equal_2_10"):
        transformers_utils.is_flash_attn_greater_or_equal_2_10 = lambda: False

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None

    if not hasattr(DynamicCache, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values: object | None = None) -> DynamicCache:
            if past_key_values is None or isinstance(past_key_values, cls):
                return past_key_values or cls()

            cache = cls()
            for layer_idx, layer_past in enumerate(past_key_values):
                key_states, value_states = layer_past[:2]
                cache.update(key_states, value_states, layer_idx)
            return cache

        DynamicCache.from_legacy_cache = _from_legacy_cache

    if not hasattr(DynamicCache, "to_legacy_cache"):
        DynamicCache.to_legacy_cache = lambda self: tuple((layer.keys, layer.values) for layer in self.layers)


@lru_cache(maxsize=8)
def _read_json_file(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _get_local_custom_tokenizer_class(model_dir: Path | None) -> type | None:
    if model_dir is None or not model_dir.exists():
        return None

    tokenizer_config_path = model_dir / "tokenizer_config.json"
    if not tokenizer_config_path.exists():
        return None

    tokenizer_class_name = _read_json_file(tokenizer_config_path).get("tokenizer_class")
    if not isinstance(tokenizer_class_name, str):
        return None

    return _load_class_from_local_module(model_dir, "tokenization_*.py", tokenizer_class_name)


def _get_local_custom_model_class(model_dir: Path | None) -> type | None:
    if model_dir is None or not model_dir.exists():
        return None

    config_path = model_dir / "config.json"
    if not config_path.exists():
        return None

    architectures = _read_json_file(config_path).get("architectures")
    if not isinstance(architectures, list) or not architectures:
        return None

    architecture_name = architectures[0]
    if not isinstance(architecture_name, str):
        return None

    return _load_class_from_local_module(model_dir, "modeling_*.py", architecture_name)


def _get_local_custom_model_config(model_dir: Path | None) -> object | None:
    if model_dir is None or not model_dir.exists():
        return None

    config_path = model_dir / "config.json"
    if not config_path.exists():
        return None

    config_class = _load_class_from_local_module(model_dir, "configuration_*.py", "BitnetConfig")
    if config_class is None:
        return None

    return config_class.from_pretrained(str(model_dir), local_files_only=True, attn_implementation="eager")


def _load_class_from_local_module(model_dir: Path, pattern: str, class_name: str) -> type | None:
    module_files = sorted(model_dir.glob(pattern))
    for module_file in module_files:
        try:
            _apply_transformers_compat_shims()
            return get_class_from_dynamic_module(
                f"{module_file.stem}.{class_name}",
                str(model_dir),
                local_files_only=True,
            )
        except Exception:
            continue
    return None


def _normalize_custom_model_config(config: object | None) -> object | None:
    if config is None:
        return None

    rope_scaling = getattr(config, "rope_scaling", None)
    rope_theta = getattr(config, "rope_theta", None)
    if (
        isinstance(rope_scaling, dict)
        and rope_scaling.get("rope_type") == "default"
        and rope_scaling.get("rope_theta") == rope_theta
    ):
        config.rope_scaling = None

    if hasattr(config, "_attn_implementation"):
        config._attn_implementation = "eager"

    return config


def _patch_custom_model_class(model_class: type | None) -> type | None:
    if model_class is None:
        return None

    patched_class = model_class
    if not hasattr(model_class, "generate"):
        patched_class = type(
            f"Patched{model_class.__name__}",
            (model_class, GenerationMixin),
            {},
        )

    tied_weights_keys = getattr(patched_class, "_tied_weights_keys", None)
    if isinstance(tied_weights_keys, list):
        patched_class._tied_weights_keys = {
            key: "model.embed_tokens.weight" for key in tied_weights_keys if key == "lm_head.weight"
        }

    return patched_class
