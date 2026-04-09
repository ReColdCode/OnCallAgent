"""多智能体相关数据模型"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


AgentName = Literal["conversation", "knowledge", "troubleshooting", "supervisor"]
IntentName = Literal["chat", "knowledge", "troubleshooting", "mixed"]


class RouteDecision(BaseModel):
    """Supervisor 路由决策"""

    target_agent: AgentName = Field(..., description="目标 agent")
    intent: IntentName = Field(..., description="问题意图")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度")
    reason: str = Field(..., description="路由原因")
    needs_collaboration: bool = Field(False, description="是否需要多 agent 串行协作")


class AgentDescriptor(BaseModel):
    """Agent 注册信息"""

    name: AgentName
    description: str
    intents: list[IntentName]
    capabilities: list[str]


class AgentExecutionResult(BaseModel):
    """统一执行结果"""

    answer: str = Field(..., description="最终回答")
    selected_agent: AgentName = Field(..., description="实际执行的主 agent")
    intent: IntentName = Field(..., description="Supervisor 识别的意图")
    route_reason: str = Field(..., description="路由原因")
    used_collaboration: bool = Field(False, description="是否使用了多 agent 协作")
    supporting_agent: Optional[AgentName] = Field(None, description="辅助 agent")
