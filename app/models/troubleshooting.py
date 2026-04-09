"""Troubleshooting 请求和响应模型"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class TroubleshootingRequest(BaseModel):
    """Troubleshooting 排查请求"""

    question: Optional[str] = Field(
        default=None,
        description="用户提供的排障问题描述，未提供时使用系统默认排查任务",
    )
    session_id: Optional[str] = Field(
        default="default",
        description="会话ID，用于追踪排查历史"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "question": "服务出现高 CPU 告警怎么排查？",
                "session_id": "session-123"
            }
        }


class AlertInfo(BaseModel):
    """告警信息"""
    alertname: str
    severity: str
    instance: str
    duration: str
    description: Optional[str] = None


class DiagnosisResponse(BaseModel):
    """排查响应（非流式）"""

    code: int = 200
    message: str = "success"
    data: Dict[str, Any]

    class Config:
        json_schema_extra = {
            "example": {
                "code": 200,
                "message": "success",
                "data": {
                    "status": "completed",
                    "troubleshooting": {
                        "possible_causes": ["线程池耗尽", "慢查询堆积"],
                        "recommendations": ["检查连接池配置", "排查热点接口"]
                    }
                }
            }
        }
