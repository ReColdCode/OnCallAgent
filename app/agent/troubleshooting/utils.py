"""Troubleshooting Agent 通用工具函数"""

from typing import List

from app.tools import get_current_time, retrieve_knowledge, search_web_for_troubleshooting


def format_tools_description(tools: List) -> str:
    """格式化工具列表为描述文本"""
    tool_descriptions = []
    for tool in tools:
        if hasattr(tool, 'name') and hasattr(tool, 'description'):
            tool_descriptions.append(f"- {tool.name}: {tool.description}")
    return "\n".join(tool_descriptions)


def get_troubleshooting_tools() -> List:
    """返回故障排查 Agent 可用的本地工具列表"""
    return [
        retrieve_knowledge,
        search_web_for_troubleshooting,
        get_current_time,
    ]
