"""统一多智能体 API"""

import json

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse
from loguru import logger

from app.models.request import ChatRequest
from app.services.multi_agent_service import multi_agent_service

router = APIRouter()


@router.post("/agent/chat")
async def multi_agent_chat(request: ChatRequest):
    """统一多智能体非流式入口"""
    try:
        logger.info(f"[会话 {request.id}] 收到多智能体对话请求: {request.question}")
        result = await multi_agent_service.query(request.question, request.id)
        return {
            "code": 200,
            "message": "success",
            "data": {
                "success": True,
                "answer": result.answer,
                "selected_agent": result.selected_agent,
                "intent": result.intent,
                "route_reason": result.route_reason,
                "used_collaboration": result.used_collaboration,
                "supporting_agent": result.supporting_agent,
                "errorMessage": None,
            },
        }
    except Exception as exc:
        logger.error(f"多智能体对话接口错误: {exc}")
        return {
            "code": 500,
            "message": "error",
            "data": {
                "success": False,
                "answer": None,
                "selected_agent": None,
                "intent": None,
                "route_reason": None,
                "used_collaboration": False,
                "supporting_agent": None,
                "errorMessage": str(exc),
            },
        }


@router.post("/agent/chat_stream")
async def multi_agent_chat_stream(request: ChatRequest):
    """统一多智能体流式入口"""
    logger.info(f"[会话 {request.id}] 收到多智能体流式请求: {request.question}")

    async def event_generator():
        async for chunk in multi_agent_service.query_stream(request.question, request.id):
            chunk_type = chunk.get("type", "unknown")

            if chunk_type == "error":
                payload = {"type": "error", "data": str(chunk.get("data", ""))}
            else:
                payload = {"type": chunk_type, "data": chunk.get("data")}

            yield {
                "event": "message",
                "data": json.dumps(payload, ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())
