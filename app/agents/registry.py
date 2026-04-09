"""Agent 注册表"""

from app.models.agent import AgentDescriptor


class AgentRegistry:
    """声明可用 agent 及其能力边界"""

    def __init__(self):
        self._agents: dict[str, AgentDescriptor] = {
            "conversation": AgentDescriptor(
                name="conversation",
                description="负责通用对话、时间查询与最终答案表达",
                intents=["chat", "mixed"],
                capabilities=["general_chat", "time_query", "answer_synthesis"],
            ),
            "knowledge": AgentDescriptor(
                name="knowledge",
                description="负责知识库检索、文档问答与事实性归纳",
                intents=["knowledge", "mixed"],
                capabilities=["rag_search", "document_qa"],
            ),
            "troubleshooting": AgentDescriptor(
                name="troubleshooting",
                description="负责故障排查、诊断建议和结构化问题分析",
                intents=["troubleshooting"],
                capabilities=["incident_diagnosis", "troubleshooting_plan", "remediation_advice"],
            ),
        }

    def list_agents(self) -> list[AgentDescriptor]:
        return list(self._agents.values())

    def get(self, name: str) -> AgentDescriptor:
        return self._agents[name]


agent_registry = AgentRegistry()
