"""Supervisor 路由服务"""

from textwrap import dedent

from langchain_qwq import ChatQwen
from loguru import logger

from app.agents.registry import agent_registry
from app.config import config
from app.models.agent import RouteDecision


class SupervisorService:
    """基于 LLM + 规则兜底的路由器"""

    def __init__(self):
        self.model = ChatQwen(
            model=config.rag_model,
            api_key=config.dashscope_api_key,
            base_url=config.dashscope_api_base,
            temperature=0,
            streaming=False,
        )

    def _build_registry_prompt(self) -> str:
        lines = []
        for descriptor in agent_registry.list_agents():
            lines.append(
                f"- {descriptor.name}: intents={descriptor.intents}, capabilities={descriptor.capabilities}, description={descriptor.description}"
            )
        return "\n".join(lines)

    def _heuristic_route(self, question: str) -> RouteDecision:
        normalized = question.lower()

        troubleshooting_keywords = [
            "告警", "报警", "故障", "日志", "监控", "cpu", "内存", "磁盘", "链路", "排查", "根因",
            "报警", "异常", "error", "metric", "monitor", "latency", "timeout", "incident",
        ]
        knowledge_keywords = [
            "文档", "知识库", "根据资料", "手册", "说明", "向量数据库", "什么是", "介绍", "原理",
            "README", "readme", "knowledge", "kb",
        ]

        has_troubleshooting = any(keyword in normalized for keyword in troubleshooting_keywords)
        has_knowledge = any(keyword in normalized for keyword in knowledge_keywords)

        if has_troubleshooting:
            return RouteDecision(
                target_agent="troubleshooting",
                intent="troubleshooting",
                confidence=0.78,
                reason="问题包含故障、告警或排查特征，适合 Troubleshooting specialist。",
                needs_collaboration=False,
            )

        if has_knowledge:
            needs_collaboration = any(keyword in normalized for keyword in ["总结", "整理", "方案", "建议", "对比"])
            return RouteDecision(
                target_agent="knowledge" if not needs_collaboration else "conversation",
                intent="mixed" if needs_collaboration else "knowledge",
                confidence=0.72,
                reason="问题更像知识检索或文档问答，适合先检索再回答。",
                needs_collaboration=needs_collaboration,
            )

        return RouteDecision(
            target_agent="conversation",
            intent="chat",
            confidence=0.65,
            reason="问题属于通用问答或闲聊，直接交给 ConversationAgent。",
            needs_collaboration=False,
        )

    async def route(self, question: str) -> RouteDecision:
        """生成路由决策"""
        registry_prompt = self._build_registry_prompt()
        router_prompt = dedent(
            """
            你是多智能体系统中的 Supervisor。
            你的任务是根据用户问题，在 conversation / knowledge / troubleshooting 三个 specialist 中做路由。

            路由规则：
            1. chat: 通用闲聊、简单问答、时间类问题
            2. knowledge: 文档问答、知识库检索、基于资料回答
            3. troubleshooting: 告警、故障、排查、根因分析、处理建议
            4. mixed: 需要先检索知识再组织自然语言回答

            只有当问题明确需要“先检索知识，再整理成面向用户答案”时才设置 needs_collaboration=true。
            请输出结构化结果，不要输出额外文本。
            """
        ).strip()

        try:
            structured_model = self.model.with_structured_output(RouteDecision)
            decision = await structured_model.ainvoke(
                [
                    ("system", router_prompt + "\n\n可用 agents:\n" + registry_prompt),
                    ("human", question),
                ]
            )
            return decision
        except Exception as exc:
            logger.warning(f"Supervisor LLM 路由失败，回退到启发式规则: {exc}")
            return self._heuristic_route(question)


supervisor_service = SupervisorService()
