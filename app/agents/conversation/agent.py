"""Conversation specialist"""

from app.agents.base import SimpleSpecialistAgent
from app.tools.time_tool import get_current_time


conversation_agent = SimpleSpecialistAgent(
    name="conversation",
    tools=[get_current_time],
    system_prompt="""
你是 ConversationAgent，负责通用对话、闲聊、简单解释和时间相关问题。

规则：
1. 优先直接回答清晰的通用问题。
2. 只有在问题涉及当前时间、日期、时区时才调用时间工具。
3. 不要假装自己能查询知识库、日志、监控或运维系统。
4. 如果上游提供了辅助上下文，请基于上下文生成自然、清晰、面向用户的最终回答。
""".strip(),
)
