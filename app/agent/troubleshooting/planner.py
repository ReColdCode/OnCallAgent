"""
Planner 节点：制定执行计划
基于 LangGraph 官方教程实现
"""

from textwrap import dedent
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_qwq import ChatQwen
from pydantic import BaseModel, Field
from loguru import logger

from app.config import config
from app.tools import retrieve_knowledge
from .state import PlanExecuteState
from .utils import format_tools_description, get_troubleshooting_tools


class Plan(BaseModel):
    """计划的输出格式"""
    steps: List[str] = Field(
        description="完成任务所需的不同步骤。这些步骤应该按顺序执行，每一步都建立在前一步的基础上。"
    )


MAX_PLAN_STEPS = 3
UNSUPPORTED_TOOL_HINTS = [
    "query_logs",
    "get_metrics",
    "query_database",
    "monitor",
    "mcp",
]


def _canonical_knowledge_step(input_text: str) -> str:
    return f"使用 retrieve_knowledge 检索与问题“{input_text}”最相关的内部处理方案和历史经验。"


def _canonical_web_step(input_text: str) -> str:
    return f"如果内部知识库证据不足，使用 search_web_for_troubleshooting 搜索与问题“{input_text}”相关的官方文档或公开排障资料进行补充。"


def _build_fallback_plan(input_text: str) -> List[str]:
    """构造一个稳定、精简的默认排查计划"""
    return [
        _canonical_knowledge_step(input_text),
        _canonical_web_step(input_text),
    ]


def _sanitize_plan_steps(plan_steps: List[str], input_text: str) -> List[str]:
    """限制步骤数量，并收敛为“知识库 -> 联网补证”的稳定流程。"""
    if not plan_steps:
        return _build_fallback_plan(input_text)

    has_knowledge = False
    has_web = False
    for step in plan_steps:
        lower_step = step.lower()
        if any(hint in lower_step for hint in UNSUPPORTED_TOOL_HINTS):
            logger.warning(f"Planner 生成了不可用工具步骤，已忽略: {step}")
            continue

        if "retrieve_knowledge" in lower_step or "知识库" in step or "内部处理方案" in step:
            has_knowledge = True
            continue

        if (
            "search_web_for_troubleshooting" in lower_step
            or "联网" in step
            or "公开资料" in step
            or "官方文档" in step
        ):
            has_web = True
            continue

    sanitized = [_canonical_knowledge_step(input_text)]
    if has_web or not has_knowledge:
        sanitized.append(_canonical_web_step(input_text))
    else:
        sanitized.append(_canonical_web_step(input_text))

    return sanitized[:2]


# Planner 提示词
planner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            dedent("""
                作为一个专家级别的规划者，你需要将复杂的任务分解为可执行的步骤。

                可用工具列表（用于制定计划时参考）：

                {tools_description}

                注意：你的职责是制定计划，实际的工具调用由 Executor 负责执行。

                {experience_context}

                对于给定的任务，请创建一个简单的、逐步的计划来完成它。计划应该：
                - 将任务分解为逻辑上独立的步骤
                - 每个步骤应该明确使用哪些工具(如果需要工具的话)来获取信息, 最好能同时提供工具执行所需要的参数
                - 步骤之间应该有清晰的依赖关系
                - 步骤描述要具体、可操作
                - 计划总步数必须控制在 1 到 2 步之间
                - 计划只能包含两种类型的步骤：`retrieve_knowledge` 和 `search_web_for_troubleshooting`
                - 不要规划 get_current_time，不要规划 query_logs、get_metrics、MCP 等不存在或当前不可用的工具
                - **如果有相关经验文档，请参考其中的方法和步骤制定计划**

                优先策略：
                - 优先使用 retrieve_knowledge 检索内部知识库
                - 只有在知识库证据不足时，才使用 search_web_for_troubleshooting 搜索公开资料
                示例输入："服务响应变慢应该怎么排查"
                示例输出：
                步骤1: 使用 retrieve_knowledge 检索与服务响应变慢相关的内部处理方案
                步骤2: 如果内部资料不足，使用 search_web_for_troubleshooting 搜索该问题的公开排障资料
            """).strip(),
        ),
        ("placeholder", "{messages}"),
    ]
)


async def planner(state: PlanExecuteState) -> Dict[str, Any]:
    """
    规划节点：根据用户输入生成执行计划

    流程：
    1. 先查询内部文档，获取相关经验和最佳实践
    2. 基于经验文档和可用工具制定执行计划
    """
    logger.info("=== Planner：制定执行计划 ===")

    input_text = state.get("input", "")
    logger.info(f"用户输入: {input_text}")

    try:
        # 步骤1: 查询内部文档获取相关经验
        logger.info("查询内部文档，寻找相关经验...")
        experience_docs = ""
        try:
            # retrieve_knowledge 使用 response_format="content_and_artifact"
            # ainvoke() 只返回 content（字符串），不是元组
            context_str = await retrieve_knowledge.ainvoke({"query": input_text})
            if context_str and context_str.strip():
                experience_docs = context_str
                logger.info(f"找到相关经验文档，长度: {len(experience_docs)}")
            else:
                logger.info("未找到相关经验文档")
        except Exception as e:
            logger.warning(f"查询内部文档失败: {e}")

        # 步骤2: 获取可用工具列表
        all_tools = get_troubleshooting_tools()
        logger.info(f"可用工具数量: 本地 {len(all_tools)}")

        # 格式化工具描述
        tools_description = format_tools_description(all_tools)

        # 步骤3: 格式化经验文档上下文
        if experience_docs:
            experience_context = dedent(f"""
                ## 相关经验文档

                以下是从知识库中检索到的相关经验和最佳实践，请参考这些经验制定执行计划：

                {experience_docs}

                ---
            """).strip()
        else:
            experience_context = ""

        # 步骤4: 创建 LLM 并生成计划
        llm = ChatQwen(
            model=config.rag_model,
            api_key=config.dashscope_api_key,
            base_url=config.dashscope_api_base,
            temperature=0
        )

        planner_chain = planner_prompt | llm.with_structured_output(Plan)

        # 调用 LLM 生成计划
        plan_result = await planner_chain.ainvoke({
            "messages": [("user", input_text)],
            "tools_description": tools_description,
            "experience_context": experience_context
        })

        # 提取步骤列表
        if isinstance(plan_result, Plan):
            plan_steps = plan_result.steps
        else:
            # 如果返回的是字典，提取 steps 字段
            plan_steps = plan_result.get("steps", [])  # type: ignore

        plan_steps = _sanitize_plan_steps(plan_steps, input_text)

        logger.info(f"计划已生成并清洗，共 {len(plan_steps)} 个步骤")
        for i, step in enumerate(plan_steps, 1):
            logger.info(f"  步骤{i}: {step}")

        return {
            "plan": plan_steps,
            "cached_knowledge_query": input_text,
            "cached_knowledge_context": experience_docs,
        }

    except Exception as e:
        logger.error(f"生成计划失败: {e}", exc_info=True)
        # 返回一个默认计划
        return {
            "plan": _build_fallback_plan(input_text),
            "cached_knowledge_query": input_text,
            "cached_knowledge_context": "",
        }
