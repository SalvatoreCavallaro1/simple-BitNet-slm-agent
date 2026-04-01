from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator

from .config import Settings, get_settings
from .logging_config import get_logger

logger = get_logger(__name__)

_ACTIVE_TRACE: ContextVar[Any | None] = ContextVar("langfuse_active_trace", default=None)


@dataclass
class ObservationHandle:
    raw: Any | None = None
    enabled: bool = False
    output: Any | None = None
    metadata: dict[str, Any] | None = None
    input_payload: Any | None = None
    context_manager: Any | None = None
    is_trace_root: bool = False

    def set_output(self, output: Any) -> None:
        self.output = output

    def merge_metadata(self, metadata: dict[str, Any]) -> None:
        if self.metadata is None:
            self.metadata = {}
        self.metadata.update(metadata)


class LangfuseInstrumentation:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.enabled = False
        self.client: Any | None = None

        if (
            not self.settings.langfuse_enabled
            or not self.settings.langfuse_public_key
            or not self.settings.langfuse_secret_key
        ):
            return

        try:
            from langfuse import Langfuse

            kwargs: dict[str, Any] = {
                "public_key": self.settings.langfuse_public_key,
                "secret_key": self.settings.langfuse_secret_key,
            }
            if self.settings.langfuse_host:
                kwargs["host"] = self.settings.langfuse_host

            self.client = Langfuse(**kwargs)
            self.enabled = True
        except Exception as exc:
            logger.warning(
                "Langfuse disabled",
                extra={"node": "langfuse", "reason": str(exc)},
            )

    @contextmanager
    def trace(
        self,
        name: str,
        input_payload: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        if not self.enabled or self.client is None:
            yield ObservationHandle()
            return

        if self._supports_current_observation_api():
            context_manager = self._safe_start_current_observation(
                name=name,
                input_payload=input_payload,
                metadata=metadata,
            )
            if context_manager is None:
                yield ObservationHandle()
                return

            raw = self._safe_context_enter(context_manager)
            if raw is None:
                yield ObservationHandle()
                return

            handle = ObservationHandle(
                raw=raw,
                enabled=True,
                metadata=metadata,
                input_payload=input_payload,
                context_manager=context_manager,
                is_trace_root=True,
            )
            token = _ACTIVE_TRACE.set(raw)
            try:
                yield handle
            finally:
                _ACTIVE_TRACE.reset(token)
                self._safe_finalize(handle)
                self.flush()
            return

        trace = self._safe_create_trace(name=name, input_payload=input_payload, metadata=metadata)
        if trace is None:
            yield ObservationHandle()
            return

        handle = ObservationHandle(raw=trace, enabled=True, metadata=metadata, input_payload=input_payload)
        token = _ACTIVE_TRACE.set(trace)
        try:
            yield handle
        finally:
            _ACTIVE_TRACE.reset(token)
            self._safe_finalize(handle)
            self.flush()

    @contextmanager
    def span(
        self,
        name: str,
        input_payload: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        if not self.enabled or self.client is None:
            yield ObservationHandle()
            return

        if self._supports_current_observation_api():
            context_manager = self._safe_start_current_observation(
                name=name,
                input_payload=input_payload,
                metadata=metadata,
            )
            if context_manager is None:
                yield ObservationHandle()
                return

            raw = self._safe_context_enter(context_manager)
            if raw is None:
                yield ObservationHandle()
                return

            handle = ObservationHandle(
                raw=raw,
                enabled=True,
                metadata=metadata,
                input_payload=input_payload,
                context_manager=context_manager,
            )
            try:
                yield handle
            finally:
                self._safe_finalize(handle)
            return

        trace = _ACTIVE_TRACE.get()
        span = self._safe_create_span(trace=trace, name=name, input_payload=input_payload, metadata=metadata)
        if span is None:
            yield ObservationHandle()
            return

        handle = ObservationHandle(raw=span, enabled=True, metadata=metadata, input_payload=input_payload)
        try:
            yield handle
        finally:
            self._safe_finalize(handle)

    def flush(self) -> None:
        if not self.enabled or self.client is None:
            return
        flush = getattr(self.client, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                return

    def _safe_create_trace(self, name: str, input_payload: Any | None, metadata: dict[str, Any] | None) -> Any | None:
        try:
            create_trace = getattr(self.client, "trace", None)
            if callable(create_trace):
                return create_trace(name=name, input=input_payload, metadata=metadata)
        except Exception as exc:
            logger.warning("Trace creation failed", extra={"node": "langfuse", "reason": str(exc)})
        return None

    def _safe_create_span(
        self,
        trace: Any | None,
        name: str,
        input_payload: Any | None,
        metadata: dict[str, Any] | None,
    ) -> Any | None:
        if trace is not None:
            create_span = getattr(trace, "span", None)
            if callable(create_span):
                try:
                    return create_span(name=name, input=input_payload, metadata=metadata)
                except Exception:
                    pass

        if self.client is None:
            return None

        create_span = getattr(self.client, "span", None)
        trace_id = getattr(trace, "id", None) or getattr(trace, "trace_id", None)
        if callable(create_span) and trace_id is not None:
            try:
                return create_span(trace_id=trace_id, name=name, input=input_payload, metadata=metadata)
            except Exception as exc:
                logger.warning("Span creation failed", extra={"node": "langfuse", "reason": str(exc)})
        return None

    def _supports_current_observation_api(self) -> bool:
        if self.client is None:
            return False
        return callable(getattr(self.client, "start_as_current_observation", None))

    def _safe_start_current_observation(
        self,
        name: str,
        input_payload: Any | None,
        metadata: dict[str, Any] | None,
    ) -> Any | None:
        if self.client is None:
            return None

        start_current = getattr(self.client, "start_as_current_observation", None)
        if not callable(start_current):
            return None

        try:
            return start_current(
                name=name,
                as_type="span",
                input=input_payload,
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning(
                "Observation creation failed",
                extra={"node": "langfuse", "reason": str(exc)},
            )
            return None

    def _safe_context_enter(self, context_manager: Any) -> Any | None:
        enter = getattr(context_manager, "__enter__", None)
        if not callable(enter):
            return None

        try:
            return enter()
        except Exception as exc:
            logger.warning(
                "Observation context enter failed",
                extra={"node": "langfuse", "reason": str(exc)},
            )
            return None

    def _safe_finalize(self, handle: ObservationHandle) -> None:
        raw = handle.raw
        if raw is None:
            return

        if handle.context_manager is not None:
            update = getattr(raw, "update", None)
            if callable(update):
                try:
                    update_kwargs: dict[str, Any] = {}
                    if handle.output is not None:
                        update_kwargs["output"] = handle.output
                    if handle.metadata is not None:
                        update_kwargs["metadata"] = handle.metadata
                    if update_kwargs:
                        update(**update_kwargs)
                except Exception:
                    pass

            exit_context = getattr(handle.context_manager, "__exit__", None)
            if callable(exit_context):
                try:
                    exit_context(None, None, None)
                except Exception:
                    return
            return

        update = getattr(raw, "update", None)
        if callable(update):
            try:
                update(metadata=handle.metadata)
            except Exception:
                pass

        end = getattr(raw, "end", None)
        if callable(end):
            try:
                if handle.output is not None and handle.metadata is not None:
                    end(output=handle.output, metadata=handle.metadata)
                    return
            except TypeError:
                pass
            except Exception:
                return

            try:
                if handle.output is not None:
                    end(output=handle.output)
                else:
                    end()
            except Exception:
                return


@lru_cache(maxsize=1)
def get_langfuse_instrumentation() -> LangfuseInstrumentation:
    return LangfuseInstrumentation()
