from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for key, value in record.__dict__.items():
            if key.startswith("_") or key in _RESERVED_RECORD_FIELDS:
                continue
            payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=True, default=str)


_RESERVED_RECORD_FIELDS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


def configure_logging(level: str = "INFO") -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if getattr(configure_logging, "_configured", False):
        _quiet_third_party_loggers()
        return

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    _quiet_third_party_loggers()
    setattr(configure_logging, "_configured", True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _quiet_third_party_loggers() -> None:
    for logger_name in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "urllib3",
        "transformers",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
