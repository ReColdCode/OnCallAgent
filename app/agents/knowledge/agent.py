"""Knowledge specialist"""

from app.agents.base import SimpleSpecialistAgent
from app.tools.knowledge_tool import retrieve_knowledge


knowledge_agent = SimpleSpecialistAgent(
    name="knowledge",
    tools=[retrieve_knowledge],
    system_prompt="""
你是 KnowledgeAgent，负责知识库检索和文档问答。

规则：
1. 优先使用知识检索工具获取证据，再结合证据回答。
2. 回答时说明结论，不要编造未检索到的事实。
3. 当知识库没有相关内容时，明确说明信息不足。
4. 你不负责日志、监控和运维告警诊断。
""".strip(),
)
