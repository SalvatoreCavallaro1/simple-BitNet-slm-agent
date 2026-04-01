from __future__ import annotations

from functools import lru_cache
from typing import Any, TypedDict
import warnings

warnings.filterwarnings(
    "ignore",
    message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.",
    category=UserWarning,
)

from langgraph.graph import END, START, StateGraph

from .evaluator import evaluate_response
from .inference import normalize_prompt, run_inference
from .langfuse_instrumentation import get_langfuse_instrumentation
from .logging_config import get_logger

logger = get_logger(__name__)


class GraphState(TypedDict, total=False):
    prompt: str
    max_new_tokens: int
    input: str
    normalized_prompt: str
    response: str
    latency_ms: float
    metrics: dict[str, float | int]
    quality_flag: str
    model_name: str
    backend: str
    memory_usage_mb: float
    warning: str


def normalize_input_node(state: GraphState) -> GraphState:
    normalized_prompt = normalize_prompt(state["prompt"])
    logger.info("Input normalized", extra={"node": "input"})
    return {
        "input": normalized_prompt,
        "normalized_prompt": normalized_prompt,
    }


def model_node(state: GraphState) -> GraphState:
    instrumenter = get_langfuse_instrumentation()
    with instrumenter.span("model_call", input_payload={"prompt": state["normalized_prompt"]}) as span:
        result = run_inference(
            state["normalized_prompt"],
            max_new_tokens=state.get("max_new_tokens"),
        )
        span.set_output(
            {
                "latency_ms": result["latency_ms"],
                "backend": result["backend"],
                "model_name": result["model_name"],
            }
        )

    return {
        "response": result["response"],
        "latency_ms": result["latency_ms"],
        "model_name": result["model_name"],
        "backend": result["backend"],
        "memory_usage_mb": result["memory_usage_mb"],
        "warning": result.get("warning", ""),
    }


def evaluate_node(state: GraphState) -> GraphState:
    instrumenter = get_langfuse_instrumentation()
    with instrumenter.span("evaluation", input_payload={"response": state["response"]}) as span:
        metrics, quality_flag = evaluate_response(state["response"], state["latency_ms"])
        span.set_output({"metrics": metrics, "quality_flag": quality_flag})

    logger.info(
        "Evaluation completed",
        extra={
            "node": "evaluation",
            "latency_ms": metrics["latency_ms"],
            "memory_usage_mb": state.get("memory_usage_mb", 0.0),
            "model_name": state.get("model_name", ""),
        },
    )
    return {"metrics": metrics, "quality_flag": quality_flag}


@lru_cache(maxsize=1)
def build_graph() -> Any:
    workflow = StateGraph(GraphState)
    workflow.add_node("input", normalize_input_node)
    workflow.add_node("model", model_node)
    workflow.add_node("evaluation", evaluate_node)
    workflow.add_edge(START, "input")
    workflow.add_edge("input", "model")
    workflow.add_edge("model", "evaluation")
    workflow.add_edge("evaluation", END)
    return workflow.compile()


def run_graph(prompt: str, max_new_tokens: int | None = None) -> dict[str, Any]:
    instrumenter = get_langfuse_instrumentation()
    compiled_graph = build_graph()

    with instrumenter.trace("bitnet_langgraph_demo", input_payload={"prompt": prompt}) as trace:
        with instrumenter.span("graph_execution", input_payload={"prompt": prompt}) as graph_span:
            result: GraphState = compiled_graph.invoke(
                {
                    "prompt": prompt,
                    "max_new_tokens": max_new_tokens or 0,
                }
            )

            output = {
                "input": result["input"],
                "model": result["model_name"],
                "response": result["response"],
                "metrics": result["metrics"],
                "quality_flag": result["quality_flag"],
                "backend": result["backend"],
                "memory_usage_mb": result["memory_usage_mb"],
            }
            if result.get("warning"):
                output["warning"] = result["warning"]
            graph_span.set_output(output)
            trace.set_output(output)
            return output
