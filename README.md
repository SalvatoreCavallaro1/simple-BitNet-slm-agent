# bitnet-langgraph-demo

An educational local Python project for running a BitNet-quantized language model on CPU, wrapping it in a minimal LangGraph pipeline, and optionally tracing execution with Langfuse.

## What is BitNet?

BitNet is Microsoft's family of low-bit language model techniques and runtimes designed to make local inference lighter and more efficient. The official Microsoft BitNet runtime is `bitnet.cpp`, a CPU-focused inference stack for 1-bit and ternary-style models.

## Why 1-bit quantization matters

Traditional dense models store each weight with 16-bit or 32-bit precision. BitNet-style quantization reduces that footprint dramatically. The practical benefit for local demos is simple:

- smaller model artifacts
- lower memory pressure
- better CPU feasibility
- cheaper experimentation on laptops and desktops

## CPU-friendly inference

This demo is CPU-only by design.

- Default path: load `1bitLLM/bitnet_b1_58-large` through Hugging Face Transformers on `device="cpu"`.
- Optional path: if you provide a compatible Microsoft BitNet runtime checkout plus a local GGUF model, the loader switches to the official runtime wrapper.
- Safe defaults keep generation short: `MAX_NEW_TOKENS=128`, deterministic decoding, bounded thread count, `MODEL_TRUST_REMOTE_CODE=1`, `MODEL_USE_FAST_TOKENIZER=0`, and `TORCH_COMPILE_DISABLE=1` so Windows CPU runs do not require Visual C++ `cl.exe`.

## Architecture

```text
             +-------------------+
prompt ----> | Input Node        |
             | normalize text    |
             +---------+---------+
                       |
                       v
             +-------------------+
             | Model Node        |
             | BitNet generate   |
             | latency + memory  |
             +---------+---------+
                       |
                       v
             +-------------------+
             | Evaluator Node    |
             | chars / words /   |
             | latency / quality |
             +---------+---------+
                       |
                       v
             structured JSON output
```

## Quickstart

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment when needed

PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Git Bash / macOS / Linux:

```bash
source .venv/bin/activate
```

If you do not activate it, use the virtualenv-local Python explicitly:

PowerShell:

```powershell
.venv\Scripts\python.exe --version
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python --version
```

### 3. Install dependencies

```bash
make setup
```

Direct command without `make`:

PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

If you want Langfuse support as well:

```bash
.venv/bin/python -m pip install -e ".[observability]"
```

On Windows with a standard virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[observability]"
```

### 4. Configure environment

```bash
cp .env.example .env
```

PowerShell equivalent:

```powershell
Copy-Item .env.example .env
```

Important for Windows CPU-only runs:

- keep `TORCH_COMPILE_DISABLE=1` in `.env`
- this disables `torch.compile` for the BitNet Transformers path
- without it, some Windows setups fail with `Compiler: cl is not found`
- keep `MODEL_TRUST_REMOTE_CODE=1` because `1bitLLM/bitnet_b1_58-large` ships custom `modeling_bitnet.py` and `tokenization_bitnet.py`
- keep `MODEL_USE_FAST_TOKENIZER=0` because the model repo provides a custom SentencePiece tokenizer

### 5. Download the model locally

```bash
make download-model
```

Direct command without `make`:

PowerShell:

```powershell
.venv\Scripts\python.exe scripts\download_model.py
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python scripts/download_model.py
```

This stores the checkpoint under `models/1bitLLM__bitnet_b1_58-large/` by default.

To download this exact model explicitly:

PowerShell:

```powershell
.venv\Scripts\python.exe scripts\download_model.py --model-name 1bitLLM/bitnet_b1_58-large
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python scripts/download_model.py --model-name 1bitLLM/bitnet_b1_58-large
```

### 6. Run the CLI

```bash
make run-cli PROMPT="Explain what quantization is"
```

Direct invocation:

PowerShell:

```powershell
.venv\Scripts\python.exe -m app.cli --prompt "Explain what quantization is"
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python -m app.cli --prompt "Explain what quantization is"
```

### 7. Run the local API

```bash
make run-api
```

Direct command without `make`:

PowerShell:

```powershell
.venv\Scripts\python.exe -m app.api
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python -m app.api
```

Then call:

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain BitNet in plain English"}'
```

## Optional Langfuse tracing

Install the optional extra and set these environment variables:

```env
LANGFUSE_ENABLED=1
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

`LANGFUSE_BASE_URL` is also accepted as an alias for `LANGFUSE_HOST`.
Set `LANGFUSE_ENABLED=0` to disable tracing without removing your keys.

When configured, the app creates:

- one trace per graph execution
- a `graph_execution` span
- a `model_call` span
- an `evaluation` span

If Langfuse is not installed or not configured, tracing is skipped without failing the run.

## Optional Microsoft BitNet runtime

The loader prefers the official runtime if a compatible local setup is available. Set:

```env
BITNET_RUNTIME_REPO=/path/to/microsoft-BitNet
BITNET_RUNTIME_SCRIPT=run_inference.py
BITNET_RUNTIME_MODEL=/path/to/model.gguf
BITNET_RUNTIME_THREADS=8
```

If those variables are absent, the project falls back to Transformers CPU inference for `1bitLLM/bitnet_b1_58-large`.

## CLI output shape

```json
{
  "input": "Explain what quantization is",
  "model": "bitnet_b1_58-large",
  "response": "...",
  "metrics": {
    "word_count": 42,
    "char_count": 245,
    "latency_ms": 1532.74
  },
  "quality_flag": "ok",
  "backend": "transformers-cpu",
  "memory_usage_mb": 3120.48
}
```

## Expected latency on CPU

This depends heavily on your machine.

- first load can take 30 to 120 seconds because weights must be mapped into memory
- short prompts on modern desktop CPUs often return in tens of seconds, not milliseconds
- after `Model loaded`, the terminal can remain quiet for minutes while `generate()` runs on CPU
- smaller `MAX_NEW_TOKENS` values reduce both latency and memory pressure

Treat this repository as a learning playground, not a benchmark harness.

## Troubleshooting memory issues

- reduce `MAX_NEW_TOKENS` to `32` or `64`
- set `TORCH_NUM_THREADS=4` or lower
- close other large apps before loading the model
- make sure you downloaded the local checkpoint before running the CLI
- if Transformers loading is too heavy for your machine, use a compatible BitNet runtime + GGUF model path instead
- if you see `Compiler: cl is not found`, confirm `TORCH_COMPILE_DISABLE=1` is set in `.env` or in your shell before running the CLI

## Using `1bitLLM/bitnet_b1_58-large`

This repository is configured for `1bitLLM/bitnet_b1_58-large` by default.

1. Install dependencies so `sentencepiece` is available.
2. Copy `.env.example` to `.env` if you have not done it already.
3. Run `scripts/download_model.py` or `make download-model`.
4. Confirm `.env` contains:

```env
MODEL_NAME=1bitLLM/bitnet_b1_58-large
MODEL_DIR=models/1bitLLM__bitnet_b1_58-large
MODEL_TRUST_REMOTE_CODE=1
MODEL_USE_FAST_TOKENIZER=0
```

The Hugging Face repo also includes Python source files such as `configuration_bitnet.py`, `modeling_bitnet.py`, and `tokenization_bitnet.py`, so the downloader keeps `*.py` files locally and the loader enables trusted custom code for this model.

On Python 3.14 with current `transformers`, this model needs a few compatibility shims because the upstream repo was published against an older Transformers API. The project applies those shims automatically and disables KV-cache generation for this model to keep local CPU inference working.

## Known limitations

- the default model is large for a pure CPU demo, so first-token latency can be noticeable
- the Microsoft BitNet runtime path is optional and depends on a compatible local GGUF model
- this project is intentionally simple and omits batching, streaming, retries, and persistence
- tests use a tiny Hugging Face model override instead of the default checkpoint to stay fast

## Test

```bash
make test
```

Direct command without `make`:

PowerShell:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Git Bash / macOS / Linux:

```bash
.venv/bin/python -m pytest -q
```
