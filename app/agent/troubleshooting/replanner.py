"""
Replanner 节点：重新规划或生成最终响应
基于 LangGraph 官方教程实现
"""

import re
from textwrap import dedent
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_qwq import ChatQwen
from pydantic import BaseModel, Field
from loguru import logger

from app.config import config
from .state import PlanExecuteState
from .utils import format_tools_description, get_troubleshooting_tools


class Response(BaseModel):
    """最终响应的格式"""
    response: str = Field(description="对用户的最终响应")


class Act(BaseModel):
    """重新规划的输出格式"""
    action: str = Field(
        description="""下一步的行动，必须是以下三种之一：
        - 'continue': 当前计划合理，继续执行下一个步骤
        - 'replan': 当前计划需要调整，提供新的步骤列表
        - 'respond': 计划已完成且信息充足，生成最终响应"""
    )
    # action 为 'replan' 时，新的步骤列表（会替换当前剩余计划）
    new_steps: List[str] = Field(
        default_factory=list,
        description="新的步骤列表（如果 action 是 'replan'，这些步骤会替换剩余计划）"
    )


# Replanner 提示词
replanner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            dedent("""
                作为一个重新规划专家，你需要根据已执行的步骤决定下一步行动。

                可用工具列表（用于制定计划时参考）：

                {tools_description}

                注意：你的职责是制定或调整计划，实际的工具调用由 Executor 负责执行。

                你有三个选择（按优先级排序）：

                **1. 'respond' - 信息充足，立即生成最终响应** 【最高优先级】
                   - 使用场景：当前信息已经足够回答用户问题
                   - 决策标准：
                     * 已执行步骤 >= 2 且获取了关键信息
                     * 或者已执行步骤 >= 3（无论结果如何）
                     * 或者当前信息完全满足任务需求
                   - ⚠️ 不要等到"完美"才响应，"足够好"就应该立即 respond

                **2. 'continue' - 当前计划合理，继续执行** 【次优先级】
                   - 使用场景：剩余计划合理且必要
                   - 决策标准：剩余步骤确实能提供关键信息
                   - ⚠️ 如果剩余步骤不是"必需"的，应选择 respond

                **3. 'replan' - 当前计划有严重问题** 【最低优先级，谨慎使用】
                   - 使用场景：原计划明显错误或遗漏关键步骤
                   - ⚠️ **严格限制**：
                     * 新步骤数量必须 <= 当前剩余步骤数
                     * 优先简化计划，不要添加不必要的步骤
                     * 总步骤数已执行 >= 3 次时，禁止 replan，只能 respond

                评估标准：
                - 当前信息是否已经足够解决用户问题？【最关键】
                - 已执行步骤是否成功获取了核心信息？
                - 剩余步骤是否真的"必需"？
                - 已执行步骤数是否过多（>= 3）？如果是，立即 respond

                **决策优先级口诀：** 
                "优先结束 > 保持不变 > 调整计划"
                "信息足够就响应，不要追求完美"

                补充原则：
                - 优先基于内部知识库形成结论
                - 如果内部资料不足，可以安排联网搜索补证
                - 最终响应中要区分“知识库依据”和“公开资料依据”
            """).strip(),
        ),
        ("placeholder", "{messages}"),
    ]
)

# 最终响应生成提示词
response_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            dedent("""
                根据原始任务和已执行步骤的结果，生成一个全面的最终响应。

                响应要求：
                - 清晰、结构化
                - 基于实际数据，不要编造
                - 如果某些步骤失败，要诚实说明
                - 使用 Markdown 格式
                - 明确区分内部知识库依据与联网搜索依据
                - 如果缺少实时系统数据，要直接说明结论属于经验性排查建议
            """).strip(),
        ),
        ("placeholder", "{messages}"),
    ]
)


async def replanner(state: PlanExecuteState) -> Dict[str, Any]:
    """
    重新规划节点：决定是继续、调整计划还是生成最终响应

    三种决策：
    1. continue - 继续执行当前计划
    2. replan - 调整计划（替换剩余步骤）
    3. respond - 生成最终响应
    """
    logger.info("=== Replanner：重新规划 ===")

    input_text = state.get("input", "")
    plan = state.get("plan", [])
    past_steps = state.get("past_steps", [])

    logger.info(f"剩余计划步骤: {len(plan)}")
    logger.info(f"已执行步骤: {len(past_steps)}")

    if past_steps and plan:
        latest_step, latest_result = past_steps[-1]
        latest_step_lower = str(latest_step).lower()
        latest_result_text = str(latest_result)

        if "retrieve_knowledge" in latest_step_lower:
            if _knowledge_result_is_sufficient(input_text, latest_result_text):
                logger.info("知识库结果已足够支撑排查建议，直接生成最终响应")
                llm = ChatQwen(
                    model=config.rag_model,
                    api_key=config.dashscope_api_key,
                    base_url=config.dashscope_api_base,
                    temperature=0
                )
                return await _generate_response(state, llm)

            next_plan = [step for step in plan if "search_web_for_troubleshooting" in step.lower()]
            if next_plan:
                logger.info("知识库证据不足，继续执行联网补证步骤")
                return {"plan": next_plan}

    # ⚠️ 强制限制：如果已执行步骤过多，直接生成响应
    MAX_STEPS = 3
    if len(past_steps) >= MAX_STEPS:
        logger.warning(f"已执行 {len(past_steps)} 个步骤，超过最大限制 {MAX_STEPS}，强制生成最终响应")
        llm = ChatQwen(
            model=config.rag_model,
            api_key=config.dashscope_api_key,
            base_url=config.dashscope_api_base,
            temperature=0
        )
        return await _generate_response(state, llm)

    # 获取可用工具列表
    try:
        all_tools = get_troubleshooting_tools()
        logger.info(f"可用工具数量: 本地 {len(all_tools)}")
        tools_description = format_tools_description(all_tools)
    except Exception as e:
        logger.warning(f"获取工具列表失败: {e}")
        tools_description = "无法获取工具列表"

    # 创建 LLM
    llm = ChatQwen(
        model=config.rag_model,
        api_key=config.dashscope_api_key,
        base_url=config.dashscope_api_base,
        temperature=0
    )

    # 格式化已执行的步骤
    steps_summary = "\n".join([
        f"步骤: {step}\n结果: {result[:300]}..."
        for step, result in past_steps
    ])

    # 如果还有剩余计划，进行决策
    if plan:
        logger.info("还有剩余计划，评估下一步行动")

        replanner_chain = replanner_prompt | llm.with_structured_output(Act)

        try:
            messages = [
                ("user", f"原始任务: {input_text}"),
                ("user", f"已执行的步骤:\n{steps_summary}"),
                ("user", f"剩余计划: {', '.join(plan)}"),
                ("user", f"⚠️ 重要提示：已执行 {len(past_steps)} 个步骤，本 agent 最多只执行 3 步，请优先考虑是否信息已足够生成响应（respond）")
            ]

            act = await replanner_chain.ainvoke({
                "messages": messages,
                "tools_description": tools_description
            })

            # 处理返回结果
            if isinstance(act, Act):
                action = act.action
                new_steps = act.new_steps
            else:
                # 如果返回的是字典
                action = act.get("action", "continue")  # type: ignore
                new_steps = act.get("new_steps", [])  # type: ignore

            logger.info(f"Replanner 决策: {action}")

            if action == "respond":
                logger.info("决定生成最终响应")
                return await _generate_response(state, llm)

            elif action == "replan":
                # ⚠️ 强制限制：新步骤数不能超过当前剩余步骤数
                if len(new_steps) > len(plan):
                    logger.warning(
                        f"新步骤数 {len(new_steps)} > 剩余步骤数 {len(plan)}，"
                        f"强制截断为 {len(plan)} 个步骤"
                    )
                    new_steps = new_steps[:len(plan)]
                
                # ⚠️ 二次检查：如果已执行步骤 >= 3，禁止 replan
                if len(past_steps) >= 3:
                    logger.warning(f"已执行 {len(past_steps)} 个步骤，禁止重新规划，强制生成响应")
                    return await _generate_response(state, llm)
                
                logger.info(f"决定调整计划，新步骤数量: {len(new_steps)}")
                if new_steps:
                    # 替换剩余计划
                    return {"plan": new_steps}
                else:
                    logger.warning("replan 但未提供新步骤，继续执行原计划")
                    return {}

            else:  # action == "continue"
                logger.info("决定继续执行当前计划")
                return {}  # 不修改状态，继续执行

        except Exception as e:
            logger.error(f"重新规划失败: {e}, 继续执行剩余计划")
            return {}

    else:
        # 没有剩余计划，生成最终响应
        logger.info("计划已执行完毕，生成最终响应")
        return await _generate_response(state, llm)


async def _generate_response(state: PlanExecuteState, llm: ChatQwen) -> Dict[str, Any]:
    """生成最终响应"""
    logger.info("生成最终响应...")

    input_text = state.get("input", "")
    past_steps = state.get("past_steps", [])

    try:
        final_response = _build_deterministic_report(input_text, past_steps)
        logger.info(f"最终响应生成完成，长度: {len(final_response)}")
        return {"response": final_response}

    except Exception as e:
        logger.error(f"生成响应失败: {e}")
        fallback_response = f"""# 故障排查报告

## 问题概述
{input_text}

## 已执行的步骤
{_format_simple_steps(past_steps)}

## 风险与说明
由于系统异常，无法进一步整理最终报告。以上是已收集的信息。
"""
        return {"response": fallback_response}


def _format_simple_steps(past_steps: list) -> str:
    """格式化步骤列表（简单版）"""
    if not past_steps:
        return "无"

    formatted = []
    for i, (step, result) in enumerate(past_steps, 1):
        result_preview = result[:200] + "..." if len(result) > 200 else result
        formatted.append(f"{i}. **{step}**\n   {result_preview}\n")

    return "\n".join(formatted)


def _build_deterministic_report(input_text: str, past_steps: list) -> str:
    """基于执行结果直接组装排查报告，避免额外 LLM 总结带来的高延迟。"""
    if not past_steps:
        return f"""# 故障排查报告

## 问题概述
{input_text}

## 可能原因
- 当前还没有获取到足够证据，建议先补充问题现象、报错信息或上下文。

## 建议排查步骤
1. 复现问题并确认影响范围。
2. 检索内部知识库中的相似案例。
3. 如内部资料不足，再检索公开文档补充信息。

## 风险与说明
- 由于缺少执行结果，本报告仅提供通用排查建议。
"""

    possible_causes: list[str] = []
    troubleshooting_steps: list[str] = []
    evidence_lines: list[str] = []
    notes: list[str] = []

    for index, (step, result) in enumerate(past_steps, start=1):
        result_text = str(result).strip()
        evidence_lines.extend(_format_evidence_block(index, step, result_text))

        lower_step = step.lower()
        lower_result = result_text.lower()

        if "retrieve_knowledge" in lower_step or "知识库" in step:
            possible_causes.append("内部知识库存在与该问题相关的历史处理经验，可优先复用已有方案。")
            troubleshooting_steps.append("优先按照知识库中的已有处理方案逐项核查配置、资源和服务状态。")
        if "search_web_for_troubleshooting" in lower_step or "联网" in step or "公开" in step:
            possible_causes.append("公开资料中可能存在同类故障案例，可用于补充根因判断与修复思路。")
            troubleshooting_steps.append("对照官方文档或公开排障资料，确认是否存在相同错误模式或限制条件。")
        if "get_current_time" in lower_step or "时间" in step:
            troubleshooting_steps.append("结合问题发生时间窗口，检查当时的部署、流量变化和相关操作记录。")
        if "失败" in result_text or "错误" in result_text:
            notes.append(f"步骤 {index} 执行过程中出现失败或错误，需要人工补查该环节。")
        if "高cpu" in lower_result or "cpu使用率" in lower_result or "cpu" in lower_result:
            possible_causes.append("高 CPU 常见原因包括热点请求、慢查询、死循环、线程池打满或异常重试。")

    if not possible_causes:
        possible_causes.append("根据当前收集到的信息，问题更像是需要结合内部经验逐步排查的典型故障场景。")

    if not troubleshooting_steps:
        troubleshooting_steps = [
            "确认问题影响范围和触发时间窗口。",
            "优先检查知识库中已有的处理方案和历史案例。",
            "如证据不足，再补充查阅公开资料并对照当前系统情况。",
        ]

    if not notes:
        notes.append("以下结论基于知识库和公开资料整理，不代表系统实时观测结果。")

    quick_judgment = list(dict.fromkeys(possible_causes))[:2]
    priority_actions = list(dict.fromkeys(troubleshooting_steps))[:3]

    return "\n".join(
        [
            "# 故障排查报告",
            "",
            f"> 问题：{input_text}",
            "",
            "## 快速判断",
            *[f"- {item}" for item in quick_judgment],
            "",
            "## 优先动作",
            *[f"{i}. {item}" for i, item in enumerate(priority_actions, start=1)],
            "",
            "## 证据摘要",
            *(evidence_lines or ["- 暂无可展示的依据摘要。"]),
            "",
            "## 说明",
            *[f"- {item}" for item in dict.fromkeys(notes)],
        ]
    )


def _knowledge_result_is_sufficient(question: str, result_text: str) -> bool:
    """判断知识库结果是否足够支撑直接生成排查建议。"""
    if not result_text:
        logger.info("知识充分性判断: empty_result=True, sufficient=False")
        return False
    if "没有找到相关信息" in result_text or "相关性不足" in result_text:
        logger.info("知识充分性判断: low_relevance_or_empty_hit=True, sufficient=False")
        return False

    ref_count = result_text.count("【参考资料")
    distances = _extract_distances(result_text)
    best_distance = min(distances) if distances else None
    avg_distance = sum(distances) / len(distances) if distances else None

    normalized_question = question.lower()
    is_troubleshooting = any(
        keyword in normalized_question
        for keyword in ["告警", "故障", "排查", "怎么", "处理", "修复", "cpu", "内存", "超时", "error"]
    )

    has_causes = any(keyword in result_text for keyword in ["常见原因", "可能原因", "原因", "根因"])
    has_steps = any(keyword in result_text for keyword in ["排查步骤", "处理方案", "建议", "步骤"])
    has_actionable_evidence = has_causes and has_steps
    strong_similarity = (
        best_distance is not None
        and avg_distance is not None
        and best_distance <= 0.65
        and avg_distance <= 0.8
    )

    sufficient = False
    if is_troubleshooting:
        sufficient = ref_count >= 2 and strong_similarity and has_actionable_evidence
    else:
        sufficient = (ref_count >= 2 and strong_similarity) or (len(result_text) >= 500 and has_actionable_evidence)

    logger.info(
        "知识充分性判断: "
        f"question_type={'troubleshooting' if is_troubleshooting else 'general'}, "
        f"ref_count={ref_count}, "
        f"best_distance={best_distance}, "
        f"avg_distance={avg_distance}, "
        f"has_causes={has_causes}, "
        f"has_steps={has_steps}, "
        f"has_actionable_evidence={has_actionable_evidence}, "
        f"strong_similarity={strong_similarity}, "
        f"result_length={len(result_text)}, "
        f"sufficient={sufficient}"
    )

    return sufficient


def _extract_distances(result_text: str) -> list[float]:
    distances: list[float] = []
    for match in re.findall(r"相关性距离:\s*([0-9.]+)", result_text):
        try:
            distances.append(float(match))
        except ValueError:
            continue
    return distances


def _format_evidence_block(index: int, step: str, result_text: str) -> list[str]:
    """将步骤结果压缩成更易读的证据摘要。"""
    step_title = _condense_text(step.strip(), 36)
    lines = [f"{index}. **{step_title}**"]

    if "【参考资料" in result_text:
        references = result_text.split("【参考资料 ")
        for ref in references[1:3]:
            block = ref.strip()
            distance = _extract_field(block, "相关性距离:")
            title = _extract_field(block, "标题:")
            source = _extract_field(block, "来源:")
            content = _extract_field(block, "内容:")
            summary = _condense_text(content, 90)

            meta_parts = []
            if title:
                meta_parts.append(f"标题：{title}")
            if source:
                meta_parts.append(f"来源：{source}")
            if distance:
                meta_parts.append(f"相关性：{distance}")

            if meta_parts:
                lines.append(f"- {' | '.join(meta_parts)}")
            if summary:
                lines.append(f"- 摘要：{summary}")

        if len(lines) == 1:
            lines.append(f"- 摘要：{_condense_text(result_text, 120)}")
        return lines

    if "联网搜索未找到相关公开资料" in result_text:
        lines.append("- 联网补证：未找到高质量公开资料，本轮主要依据内部知识库给出建议。")
        return lines

    lines.append(f"- 摘要：{_condense_text(result_text, 120)}")
    return lines


def _extract_field(block: str, field_name: str) -> str:
    marker = f"\n{field_name}"
    start = block.find(field_name)
    if start == -1:
        return ""
    start += len(field_name)
    end = block.find("\n", start)
    if end == -1:
        end = len(block)
    return block[start:end].strip()


def _condense_text(text: str, max_len: int) -> str:
    compact = " ".join(text.replace("\n", " ").split())
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rstrip() + "..."
