"""
Enterprise Agent — 基于 LangGraph 1.0+ 的企业级智能编程助手

8 大核心模块：
  M1: 安全护栏      m2_router          M3: 任务规划/工具调度
  M4: 深度 RAG     M5: 持久化检查点   M6: 记忆压缩
  M7: 自愈循环     M8: Token 流式

使用：
    from enterprise_agent.config import get_config
    from enterprise_agent.state import EnterpriseState, create_initial_state
"""

from enterprise_agent.config import (
    Config,
    ConfigValidationError,
    ModelSpec,
    get_config,
)
from enterprise_agent.state import (
    CROSS_TURN_FIELDS,
    PER_TURN_FIELDS,
    EnterpriseState,
    create_initial_state,
    fresh_turn_reset,
)

__version__ = "0.1.0"

__all__ = [
    "Config",
    "ModelSpec",
    "ConfigValidationError",
    "get_config",
    "EnterpriseState",
    "create_initial_state",
    "fresh_turn_reset",
    "PER_TURN_FIELDS",
    "CROSS_TURN_FIELDS",
]
