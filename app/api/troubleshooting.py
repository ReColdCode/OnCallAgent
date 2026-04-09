"""Troubleshooting 故障排查接口"""

import json
from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse
from loguru import logger

from app.models.troubleshooting import TroubleshootingRequest
from app.services.troubleshooting_service import troubleshooting_service

router = APIRouter()


@router.post("/troubleshooting")
async def diagnose_stream(request: TroubleshootingRequest):
    """
    Troubleshooting 故障排查接口（流式 SSE）

    **功能说明：**
    - 接收用户提交的故障排查任务
    - 使用 Plan-Execute-Replan 模式生成排查步骤与结论
    - 流式返回排查过程和结果

    **SSE 事件类型：**

    1. `status` - 状态更新
       ```json
       {
         "type": "status",
         "stage": "planning",
         "message": "正在分析问题并制定排查计划..."
       }
       ```

    2. `plan` - 排查计划制定完成
       ```json
       {
         "type": "plan",
         "stage": "plan_created",
         "message": "排查计划已制定，共 6 个步骤",
         "plan": ["步骤1: ...", "步骤2: ..."]
       }
       ```

    3. `step_complete` - 步骤执行完成
       ```json
       {
         "type": "step_complete",
         "stage": "step_executed",
         "message": "步骤执行完成 (2/6)",
         "current_step": "检索相关处理方案",
         "result_preview": "...",
         "remaining_steps": 4
       }
       ```

    4. `report` - 最终排查报告
       ```json
       {
         "type": "report",
          "stage": "final_report",
         "message": "最终排查报告已生成",
         "report": "# 故障排查报告\\n...",
         "evidence": {...}
       }
       ```

    5. `complete` - 排查完成
       ```json
       {
         "type": "complete",
         "stage": "troubleshooting_complete",
         "message": "排查流程完成",
         "troubleshooting": {...}
       }
       ```

    6. `error` - 错误信息
       ```json
       {
         "type": "error",
         "stage": "error",
         "message": "排查过程发生错误: ..."
       }
       ```

    **使用示例：**
    ```bash
    curl -X POST "http://localhost:9900/api/troubleshooting" \\
      -H "Content-Type: application/json" \\
      -d '{"question": "服务出现高 CPU 告警怎么排查？", "session_id": "session-123"}' \\
      --no-buffer
    ```

    **前端使用示例：**
    ```javascript
    const eventSource = new EventSource('/api/troubleshooting');

    eventSource.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.type === 'plan') {
        console.log('排查计划:', data.plan);
      } else if (data.type === 'step_complete') {
        console.log('步骤完成:', data.current_step);
      } else if (data.type === 'report') {
        console.log('排查报告:', data.report);
      } else if (data.type === 'complete') {
        console.log('排查完成');
        eventSource.close();
      }
    };
    ```

    Args:
        request: Troubleshooting 排查请求

    Returns:
        SSE 事件流
    """
    session_id = request.session_id or "default"
    question = (request.question or "").strip()
    logger.info(f"[会话 {session_id}] 收到 Troubleshooting 请求（流式）: {question or '未提供具体问题'}")

    async def event_generator():
        try:
            async for event in troubleshooting_service.diagnose(question=question, session_id=session_id):
                # 发送事件
                yield {
                    "event": "message",
                    "data": json.dumps(event, ensure_ascii=False)
                }

                # 如果是完成或错误事件，结束流
                if event.get("type") in ["complete", "error"]:
                    break

            logger.info(f"[会话 {session_id}] Troubleshooting 流式响应完成")

        except Exception as e:
            logger.error(f"[会话 {session_id}] Troubleshooting 流式响应异常: {e}", exc_info=True)
            yield {
                "event": "message",
                "data": json.dumps({
                    "type": "error",
                    "stage": "exception",
                    "message": f"排查异常: {str(e)}"
                }, ensure_ascii=False)
            }

    return EventSourceResponse(event_generator())
