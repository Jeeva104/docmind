"""Multi-step tool-calling agent loop powered by native Gemini function calling."""

import logging
import uuid

from app.core.config import Settings
from app.prompts import load_prompt
from app.schemas.agent import AgentChatResponse, AgentStep
from app.services.llm import LLMMessage, LLMProvider, ToolCallResult
from app.services.memory import SessionMemory
from app.services.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class AgentService:
    """Executes the iterative LLM <-> tool-execution loop up to max_iterations."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        memory: SessionMemory,
    ) -> None:
        self._settings = settings
        self._llm = llm_provider
        self._registry = tool_registry
        self._memory = memory

    async def run(self, message: str, session_id: str | None = None) -> AgentChatResponse:
        """Run the tool-calling loop until final answer or iteration cap."""
        sid = session_id or str(uuid.uuid4())
        history = self._memory.get_history(sid)

        system_prompt = load_prompt(self._settings.prompts_dir, "agent_system.v1.md")
        declarations = self._registry.declarations()

        messages: list[LLMMessage] = [
            LLMMessage(role=turn.role, content=turn.content)
            for turn in history
        ]
        messages.append(LLMMessage(role="user", content=message))

        steps: list[AgentStep] = []
        max_iterations = self._settings.agent_max_iterations
        final_answer = ""

        for iteration in range(1, max_iterations + 1):
            llm_response = await self._llm.generate_with_tools(
                messages=messages,
                tools=declarations,
                system_prompt=system_prompt,
            )

            if not llm_response.tool_calls:
                final_answer = llm_response.text or "I was unable to produce an answer."
                self._memory.append(sid, "user", message)
                self._memory.append(sid, "assistant", final_answer)
                return AgentChatResponse(
                    answer=final_answer,
                    steps=steps,
                    iterations=iteration,
                    session_id=sid,
                )

            messages.append(
                LLMMessage(
                    role="assistant",
                    content=llm_response.text,
                    tool_calls=llm_response.tool_calls,
                    raw_content=llm_response.raw_assistant_content,
                )
            )

            tool_results: list[ToolCallResult] = []
            for call in llm_response.tool_calls:
                exec_result = await self._registry.execute(call.name, call.args)
                steps.append(
                    AgentStep(
                        tool=exec_result.tool_name,
                        args=exec_result.args,
                        result_preview=exec_result.preview(),
                        latency_ms=exec_result.latency_ms,
                        success=exec_result.success,
                    )
                )
                tool_results.append(
                    ToolCallResult(
                        call_id=call.id,
                        name=call.name,
                        output=exec_result.output,
                    )
                )

            messages.append(LLMMessage(role="tool", tool_results=tool_results))

        # Reached iteration cap: ask model for a final synthesis without tools
        logger.warning("Agent reached max_iterations (%d) for session %s", max_iterations, sid)
        final_answer = await self._llm.generate(
            messages=messages
            + [
                LLMMessage(
                    role="user",
                    content=(
                        "You have reached the maximum tool-call limit. "
                        "Provide your best final answer based only on the tool results already gathered."
                    ),
                )
            ],
            system_prompt=system_prompt,
        )
        final_answer = final_answer or "Reached maximum reasoning steps before completing."

        self._memory.append(sid, "user", message)
        self._memory.append(sid, "assistant", final_answer)
        return AgentChatResponse(
            answer=final_answer,
            steps=steps,
            iterations=max_iterations,
            session_id=sid,
        )
