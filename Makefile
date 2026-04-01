PROMPT ?= Explain what quantization is.

.PHONY: setup download-model run-cli run-api test

setup:
	bash scripts/setup_env.sh

download-model:
	bash -lc 'PYTHON_BIN=".venv/bin/python"; if [ -x ".venv/Scripts/python.exe" ]; then PYTHON_BIN=".venv/Scripts/python.exe"; fi; "$$PYTHON_BIN" scripts/download_model.py'

run-cli:
	bash scripts/run_cli.sh --prompt "$(PROMPT)"

run-api:
	bash scripts/run_api.sh

test:
	bash -lc 'PYTHON_BIN=".venv/bin/python"; if [ -x ".venv/Scripts/python.exe" ]; then PYTHON_BIN=".venv/Scripts/python.exe"; fi; "$$PYTHON_BIN" -m pytest -q'
