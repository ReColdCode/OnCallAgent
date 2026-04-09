"""统一多智能体编排服务"""

from typing import Any, AsyncGenerator

from loguru import logger

from app.agents.supervisor import supervisor_service
from app.models.agent import AgentExecutionResult


class MultiAgentService:
    """Supervisor + specialists 编排器"""

    @staticmethod
    def _get_conversation_agent():
        from app.agents.conversation import conversation_agent

        return conversation_agent

    @staticmethod
    def _get_knowledge_agent():
        from app.agents.knowledge import knowledge_agent

        return knowledge_agent

    @staticmethod
    def _get_troubleshooting_agent():
        from app.agents.troubleshooting import troubleshooting_agent

        return troubleshooting_agent

    async def query(self, question: str, session_id: str) -> AgentExecutionResult:
        """非流式执行统一入口"""
        decision = await supervisor_service.route(question)
        logger.info(f"[multi-agent:{session_id}] route={decision.model_dump()}")

        if decision.intent == "troubleshooting":
            troubleshooting_agent = self._get_troubleshooting_agent()
            answer = await troubleshooting_agent.query(question, session_id)
            return AgentExecutionResult(
                answer=answer,
                selected_agent="troubleshooting",
                intent=decision.intent,
                route_reason=decision.reason,
                used_collaboration=False,
            )

        if decision.needs_collaboration:
            knowledge_agent = self._get_knowledge_agent()
            conversation_agent = self._get_conversation_agent()
            knowledge_answer = await knowledge_agent.query(question, f"{session_id}:knowledge")
            final_answer = await conversation_agent.query(
                question,
                session_id,
                external_context=knowledge_answer,
            )
            return AgentExecutionResult(
                answer=final_answer,
                selected_agent="conversation",
                intent=decision.intent,
                route_reason=decision.reason,
                used_collaboration=True,
                supporting_agent="knowledge",
            )

        if decision.target_agent == "knowledge":
            knowledge_agent = self._get_knowledge_agent()
            answer = await knowledge_agent.query(question, session_id)
        else:
            conversation_agent = self._get_conversation_agent()
            answer = await conversation_agent.query(question, session_id)

        return AgentExecutionResult(
            answer=answer,
            selected_agent=decision.target_agent,
            intent=decision.intent,
            route_reason=decision.reason,
            used_collaboration=False,
        )

    async def query_stream(
        self,
        question: str,
        session_id: str,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式执行统一入口"""
        try:
            decision = await supervisor_service.route(question)
            yield {
                "type": "route",
                "data": decision.model_dump(),
            }

            if decision.intent == "troubleshooting":
                troubleshooting_agent = self._get_troubleshooting_agent()
                yield {
                    "type": "delegation",
                    "data": {"agent": "troubleshooting", "status": "start"},
                }
                async for chunk in troubleshooting_agent.query_stream(question, session_id):
                    if chunk.get("type") == "complete":
                        yield {
                            "type": "done",
                            "data": {
                                "answer": chunk.get("data", {}).get("answer", ""),
                                "selected_agent": "troubleshooting",
                                "intent": decision.intent,
                                "route_reason": decision.reason,
                            },
                        }
                        yield {
                            "type": "delegation",
                            "data": {"agent": "troubleshooting", "status": "end"},
                        }
                        return

                    yield chunk
                return

            if decision.needs_collaboration:
                knowledge_agent = self._get_knowledge_agent()
                conversation_agent = self._get_conversation_agent()
                yield {
                    "type": "delegation",
                    "data": {"agent": "knowledge", "status": "start"},
                }
                knowledge_answer = await knowledge_agent.query(question, f"{session_id}:knowledge")
                yield {
                    "type": "delegation",
                    "data": {"agent": "knowledge", "status": "end"},
                }
                yield {
                    "type": "delegation",
                    "data": {"agent": "conversation", "status": "start"},
                }
                answer_chunks: list[str] = []
                async for chunk in conversation_agent.query_stream(
                    question,
                    session_id,
                    external_context=knowledge_answer,
                ):
                    if chunk.get("type") == "content":
                        answer_chunks.append(chunk.get("data", ""))
                        yield chunk
                    elif chunk.get("type") == "complete":
                        yield {
                            "type": "delegation",
                            "data": {"agent": "conversation", "status": "end"},
                        }
                        yield {
                            "type": "done",
                            "data": {
                                "answer": "".join(answer_chunks),
                                "selected_agent": "conversation",
                                "intent": decision.intent,
                                "route_reason": decision.reason,
                                "supporting_agent": "knowledge",
                            },
                        }
                        return
                    elif chunk.get("type") == "error":
                        yield chunk
                        return
                return

            selected_agent = (
                self._get_knowledge_agent()
                if decision.target_agent == "knowledge"
                else self._get_conversation_agent()
            )
            yield {
                "type": "delegation",
                "data": {"agent": decision.target_agent, "status": "start"},
            }
            answer_chunks: list[str] = []
            async for chunk in selected_agent.query_stream(question, session_id):
                if chunk.get("type") == "content":
                    answer_chunks.append(chunk.get("data", ""))
                    yield chunk
                elif chunk.get("type") == "complete":
                    yield {
                        "type": "delegation",
                        "data": {"agent": decision.target_agent, "status": "end"},
                    }
                    yield {
                        "type": "done",
                        "data": {
                            "answer": "".join(answer_chunks),
                            "selected_agent": decision.target_agent,
                            "intent": decision.intent,
                            "route_reason": decision.reason,
                        },
                    }
                    return
                elif chunk.get("type") == "error":
                    yield chunk
                    return
        except Exception as exc:
            logger.error(f"[multi-agent:{session_id}] 流式执行失败: {exc}")
            yield {"type": "error", "data": str(exc)}


multi_agent_service = MultiAgentService()
