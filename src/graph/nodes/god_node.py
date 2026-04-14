import logging
from typing import Dict
from src.config import settings
from src.graph.state import AgentState
from src.graph.nodes.base_node import BaseNode
from src.application.usecases.god_usecase import GodUseCase

logger = logging.getLogger(__name__)


class GodNode(BaseNode):

    def __init__(self, mcp_client=None, llm_factory=None, tools_resolver=None):
        super().__init__(mcp_client, llm_factory, tools_resolver)
        self._usecase = GodUseCase(tools_resolver=self._tools, llm_factory=self._llm_factory)

    async def _execute_logic(self, state: AgentState, span) -> Dict[str, object]:

        stream = bool(state.get("_stream", False))
        span.set_attribute("request.stream", stream)
        span.set_attribute("workshop.stream", stream)
        span.set_attribute("workshop.model", settings.LLM_MODEL)
        span.set_attribute("llm.temperature", settings.LLM_TEMPERATURE)
        span.set_attribute("llm.num_ctx", settings.LLM_NUM_CTX)
        span.set_attribute("llm.top_p", settings.LLM_TOP_P)
        span.set_attribute("llm.top_k", settings.LLM_TOP_K)
        span.set_attribute("llm.num_predict", settings.LLM_NUM_PREDICT)

        result = await self._usecase.run(state, stream=stream)

        response = result.get("response")
        content = getattr(response, "content", "") if response is not None else ""
        span.set_attribute("workshop.response.length", len(str(content or "")))

        new_messages = []
        if response:
            new_messages.append(response)

        return {
            "messages": new_messages
        }
