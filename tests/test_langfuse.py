from __future__ import annotations

from typing import Any

from app.langfuse_instrumentation import LangfuseInstrumentation


class FakeObservation:
    def __init__(self, name: str) -> None:
        self.name = name
        self.updates: list[dict[str, Any]] = []
        self.ended = False

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def end(self, **kwargs: Any) -> None:
        self.ended = True


class FakeContextManager:
    def __init__(self, observation: FakeObservation) -> None:
        self.observation = observation
        self.exited = False

    def __enter__(self) -> FakeObservation:
        return self.observation

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.exited = True


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.contexts: list[FakeContextManager] = []
        self.flush_called = False

    def start_as_current_observation(self, *, name: str, as_type: str, input: Any = None, metadata: Any = None) -> FakeContextManager:
        assert as_type == "span"
        observation = FakeObservation(name=name)
        context = FakeContextManager(observation)
        self.contexts.append(context)
        return context

    def flush(self) -> None:
        self.flush_called = True


def test_langfuse_v4_observation_api_is_supported() -> None:
    instrumentation = LangfuseInstrumentation()
    instrumentation.enabled = True
    instrumentation.client = FakeLangfuseClient()

    with instrumentation.trace("bitnet_langgraph_demo", input_payload={"prompt": "hello"}) as trace:
        with instrumentation.span("model_call", input_payload={"prompt": "hello"}) as span:
            span.set_output({"latency_ms": 1.23})
        trace.set_output({"response": "world"})

    client = instrumentation.client
    assert isinstance(client, FakeLangfuseClient)
    assert len(client.contexts) == 2
    assert client.contexts[0].observation.name == "bitnet_langgraph_demo"
    assert client.contexts[1].observation.name == "model_call"
    assert client.contexts[0].exited is True
    assert client.contexts[1].exited is True
    assert client.contexts[0].observation.updates[-1]["output"] == {"response": "world"}
    assert client.contexts[1].observation.updates[-1]["output"] == {"latency_ms": 1.23}
    assert client.flush_called is True
