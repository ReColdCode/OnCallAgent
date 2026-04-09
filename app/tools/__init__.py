"""Agent 工具集的懒加载导出，避免导入时触发重型依赖初始化"""

from importlib import import_module
from typing import Any

__all__ = ["retrieve_knowledge", "get_current_time", "search_web_for_troubleshooting"]


def __getattr__(name: str) -> Any:
    if name == "retrieve_knowledge":
        return import_module("app.tools.knowledge_tool").retrieve_knowledge
    if name == "get_current_time":
        return import_module("app.tools.time_tool").get_current_time
    if name == "search_web_for_troubleshooting":
        return import_module("app.tools.web_search_tool").search_web_for_troubleshooting
    raise AttributeError(f"module 'app.tools' has no attribute {name}")
