"""简单 specialist agent 的通用能力封装"""

from typing import Any, AsyncGenerator, Sequence

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from loguru import logger
from typing_extensions import Annotated, TypedDict

from app.config import config
from langchain_qwq import ChatQwen


class AgentState(TypedDict):
    """Agent 状态"""

    messages: Annotated[Sequence[BaseMessage], add_messages]


class SimpleSpecialistAgent:
    """带固定工具边界的轻量 agent 封装"""

    def __init__(self, *, name: str, system_prompt: str, tools: list, streaming: bool = True):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools
        self.streaming = streaming
        self.checkpointer = MemorySaver()
        self.agent = create_agent(
            ChatQwen(
                model=config.rag_model,
                api_key=config.dashscope_api_key,
                base_url=config.dashscope_api_base,
                temperature=0.4,
                streaming=streaming,
            ),
            tools=self.tools,
            checkpointer=self.checkpointer,
        )

    def _build_messages(self, question: str, external_context: str | None = None) -> list[BaseMessage]:
        content = question
        if external_context:
            content = (
                "请结合下面的上游分析结果继续处理用户问题。\n\n"
                f"上游结果:\n{external_context}\n\n"
                f"用户原始问题:\n{question}"
            )
        return [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=content),
        ]

    async def query(
        self,
        question: str,
        session_id: str,
        external_context: str | None = None,
    ) -> str:
        """非流式执行"""
        logger.info(f"[{self.name}:{session_id}] 收到查询")
        result = await self.agent.ainvoke(
            {"messages": self._build_messages(question, external_context)},
            config={"configurable": {"thread_id": session_id}},
        )
        messages = result.get("messages", [])
        if not messages:
            return ""
        last_message = messages[-1]
        return last_message.content if hasattr(last_message, "content") else str(last_message)

    async def query_stream(
        self,
        question: str,
        session_id: str,
        external_context: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式执行"""
        try:
            async for token, metadata in self.agent.astream(
                {"messages": self._build_messages(question, external_context)},
                config={"configurable": {"thread_id": session_id}},
                stream_mode="messages",
            ):
                node_name = metadata.get("langgraph_node", self.name) if isinstance(metadata, dict) else self.name
                message_type = type(token).__name__

                if message_type not in ("AIMessage", "AIMessageChunk"):
                    continue

                content_blocks = getattr(token, "content_blocks", None)
                if not content_blocks or not isinstance(content_blocks, list):
                    continue

                for block in content_blocks:
                    if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                        yield {
                            "type": "content",
                            "data": block["text"],
                            "node": node_name,
                        }

            yield {"type": "complete"}
        except Exception as exc:
            logger.error(f"[{self.name}:{session_id}] 流式执行失败: {exc}")
            yield {"type": "error", "data": str(exc)}

    def get_session_history(self, session_id: str) -> list[dict[str, str]]:
        """读取 agent 自己的会话历史"""
        try:
            checkpoint_tuple = self.checkpointer.get({"configurable": {"thread_id": session_id}})
            if not checkpoint_tuple:
                return []

            checkpoint_data = (
                checkpoint_tuple.checkpoint
                if hasattr(checkpoint_tuple, "checkpoint")
                else checkpoint_tuple[0]
            )
            messages = checkpoint_data.get("channel_values", {}).get("messages", [])

            history: list[dict[str, str]] = []
            for msg in messages:
                if isinstance(msg, SystemMessage):
                    continue
                role = "user" if isinstance(msg, HumanMessage) else "assistant"
                content = msg.content if hasattr(msg, "content") else str(msg)
                history.append({"role": role, "content": content})
            return history
        except Exception as exc:
            logger.error(f"[{self.name}:{session_id}] 读取历史失败: {exc}")
            return []

    def clear_session(self, session_id: str) -> bool:
        """清空单个 agent 的会话"""
        try:
            self.checkpointer.delete_thread(session_id)
            return True
        except Exception as exc:
            logger.error(f"[{self.name}:{session_id}] 清空会话失败: {exc}")
            return False
