from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import get_settings
from .logging_config import configure_logging
from .runner import run_prompt

app = FastAPI(title="BitNet LangGraph Demo", docs_url="/docs", redoc_url=None)


class RunRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=512)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "model": settings.model_name, "device": settings.device}


@app.post("/run")
def run_endpoint(request: RunRequest) -> dict[str, Any]:
    try:
        return run_prompt(prompt=request.prompt, max_new_tokens=request.max_new_tokens)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run("app.api:app", host=settings.api_host, port=settings.api_port, reload=False)


if __name__ == "__main__":
    main()
