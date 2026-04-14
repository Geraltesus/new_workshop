from __future__ import annotations
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict

from src.config import settings
from src.infrastructure.observability.tracing import get_tracer, record_span_error
from openinference.instrumentation import capture_span_context


tracer = get_tracer(__name__)


def _state_from_args(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if args and isinstance(args[0], dict):
        return args[0]
    state = kwargs.get("input")
    return state if isinstance(state, dict) else {}


def _config_from_args(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    config = kwargs.get("config")
    if isinstance(config, dict):
        return config
    if len(args) > 1 and isinstance(args[1], dict):
        return args[1]
    return {}


def _set_workflow_span_attributes(span, args: tuple[Any, ...], kwargs: Dict[str, Any], *, stream: bool) -> None:
    state = _state_from_args(args, kwargs)
    config = _config_from_args(args, kwargs)
    configurable = config.get("configurable") if isinstance(config.get("configurable"), dict) else {}
    messages = state.get("messages") if isinstance(state.get("messages"), list) else []

    span.set_attribute("workshop.stream", stream)
    span.set_attribute("workshop.model", settings.LLM_MODEL)
    span.set_attribute("workshop.messages.in_count", len(messages))
    span.set_attribute("workshop.recursion_limit", config.get("recursion_limit", 0))

    thread_id = configurable.get("thread_id") or state.get("session_id")
    if thread_id:
        span.set_attribute("workshop.thread_id", str(thread_id))

    if state.get("branch_path"):
        span.set_attribute("workshop.branch_path", str(state.get("branch_path")))


@dataclass(frozen=True)
class AgentWorkflow:
    """
    Фасад над скомпилированным LangGraph workflow
    Нужен, чтобы:
    - не держать вложенные классы в factory-функциях
    - централизованно оборачивать выполнение в tracing spans
    - позволить типизировать публичный контракт для API слоя
    """
    _workflow: Any

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Параметр capture_span_context необходим, поскольку OpenInference+LangChain
        отслеживает диапазоны для узлов/цепочек, не всегда прикрепляя их
        к текущему контексту OpenTelemetry для асинхронных коллбэков."""
        with capture_span_context():
            with tracer.start_as_current_span("graph.execution") as span:
                _set_workflow_span_attributes(span, args, kwargs, stream=False)
                try:
                    return await self._workflow.ainvoke(*args, **kwargs)
                except Exception as exc:
                    record_span_error(span, exc)
                    raise

    async def astream_events(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Dict[str, Any], None]:
        with capture_span_context():
            with tracer.start_as_current_span("graph.stream") as span:
                _set_workflow_span_attributes(span, args, kwargs, stream=True)
                try:
                    async for event in self._workflow.astream_events(*args, **kwargs):
                        yield event
                except Exception as exc:
                    record_span_error(span, exc)
                    raise

    async def aget_state(self, *args: Any, **kwargs: Any) -> Any:
        return await self._workflow.aget_state(*args, **kwargs)
