"""Troubleshooting specialist agent wrapper"""

from typing import Any, AsyncGenerator

from loguru import logger

from app.services.troubleshooting_service import troubleshooting_service


class TroubleshootingSpecialistAgent:
    """复用现有 troubleshooting workflow 的 specialist agent"""

    name = "troubleshooting"

    async def query(self, question: str, session_id: str) -> str:
        """非流式执行并返回最终报告"""
        final_response = ""
        async for event in troubleshooting_service.execute(question, session_id=session_id):
            if event.get("type") == "complete":
                final_response = event.get("response", "")
            elif event.get("type") == "error":
                raise RuntimeError(event.get("message", "Troubleshooting 执行失败"))
        return final_response

    async def query_stream(self, question: str, session_id: str) -> AsyncGenerator[dict[str, Any], None]:
        """透传 troubleshooting workflow 事件"""
        try:
            async for event in troubleshooting_service.execute(question, session_id=session_id):
                if event.get("type") == "error":
                    yield {"type": "error", "data": event.get("message", "Troubleshooting 执行失败")}
                    return

                if event.get("type") == "complete":
                    yield {"type": "complete", "data": {"answer": event.get("response", "")}}
                    return

                yield {
                    "type": "content",
                    "data": event.get("message", ""),
                    "stage": event.get("stage", "troubleshooting"),
                }
        except Exception as exc:
            logger.error(f"[troubleshooting:{session_id}] 执行失败: {exc}")
            yield {"type": "error", "data": str(exc)}


troubleshooting_agent = TroubleshootingSpecialistAgent()
