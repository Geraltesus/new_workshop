import logging
from typing import Dict, Optional

from src.graph.state import AgentState
from src.application.tooling.tools_resolver import ToolsResolver
from src.infrastructure.observability.tracing import (
    get_openinference_parent_context_from_capture,
    get_tracer,
    record_span_error,
)

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)


class BaseNode:
    """Базовый класс для узлов с зашитым трейсингом"""

    def __init__(
            self,
            mcp_client=None,
            llm_factory=None,
            tools_resolver: Optional[ToolsResolver] = None,
    ):
        self._mcp_client = mcp_client
        self._llm_factory = llm_factory
        self._tools = tools_resolver or ToolsResolver()

    async def __call__(self, state: AgentState) -> Dict[str, object]:
        """Execute node logic with tracing."""
        with tracer.start_as_current_span(
                f"node.{self.__class__.__name__}",
                context=get_openinference_parent_context_from_capture(),
        ) as span:
            span.set_attribute("graph.node.name", self.__class__.__name__)
            messages = state.get("messages") if isinstance(state.get("messages"), list) else []
            span.set_attribute("workshop.messages.in_count", len(messages))
            if state.get("session_id"):
                span.set_attribute("workshop.thread_id", str(state.get("session_id")))
            if state.get("branch_path"):
                span.set_attribute("workshop.branch_path", str(state.get("branch_path")))

            try:
                result = await self._execute_logic(state, span)
                out_messages = result.get("messages") if isinstance(result.get("messages"), list) else []
                span.set_attribute("workshop.messages.out_count", len(out_messages))
                return result
            except Exception as exc:
                record_span_error(span, exc)
                raise

    async def _execute_logic(self, state: AgentState, span) -> Dict[str, object]:
        """Override in subclasses to implement node-specific logic."""
        raise NotImplementedError
