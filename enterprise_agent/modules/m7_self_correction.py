"""
================================================================
m7_self_correction.py — Module 7: 自愈回环
================================================================

职责：当工具节点（主要是 code_executor）执行失败时，由本模块的节点
分析错误原因，更新 state，让 code_executor 在下一轮迭代里自动修复。

工作流（与 graph.py 的条件边配合）:
    code → 失败？
        ├─ 是 + 重试 < N → self_correct → code（回环）
        ├─ 是 + 重试 = N → 跳过到 file/synth（max_retries_reached=True）
        └─ 否 → 继续正常流程

self_correct 节点本身不直接修代码（修代码由 code_executor 在下一轮再调 LLM 时做），
它做的是：
1. retry_count++
2. 若超出上限 → max_retries_reached=True，让路由跳过 code 节点
3. 让 LLM 给出"诊断+修复指令"，写入 plan_reasoning 供下一轮 code_executor 参考

设计要点：
1. 工厂注入 cfg：max_retries 从 config 读
2. 全异步：LLM 调用 + 状态更新
3. 错误分类感知：code_syntax / code_runtime / search_api 走不同的诊断 prompt
"""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


# ============================================================
# 节点名常量
# ============================================================
NODE_SELF_CORRECT = "self_correct"


# ============================================================
# 诊断提示词
# ============================================================
DIAGNOSIS_SYSTEM_PROMPT = """你是 Python 代码错误诊断专家。

输入将给你：
- 用户原始任务
- 上一次 LLM 生成的代码
- 代码执行的错误信息（stderr / traceback）
- 错误类型（code_syntax / code_runtime / 其他）

输出要求：
- **简洁** 1-3 行说明根本原因
- 以"修复指令："开头，给出 1 条**具体可执行**的修复建议
- 不要重写完整代码（重写工作交给下一轮 code_executor）
- 不要 markdown 围栏

示例输出:
根本原因：name 'numpy' 未导入。
修复指令：在文件顶部加 `import numpy as np`，并将 'numpy' 替换为 'np'。
"""


# ============================================================
# 自愈节点
# ============================================================
def make_self_correct_node(
    cfg: Config,
    *,
    model_key: str = "gpt-4o-mini",
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂：返回 self_correct 节点。

    state.retry_count 作为重试计数器。每次该节点执行 +1，超过 cfg.correction_max_retries
    时设置 max_retries_reached=True，让路由放弃重试。
    """

    async def self_correct_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        retry = state.get("retry_count", 0) + 1
        max_retries = cfg.correction_max_retries

        # 已超上限 → 不再重试，让路由进入降级流程
        if retry > max_retries:
            logger.warning(
                f"[M7] 重试次数 {retry-1} 已达上限 {max_retries}，放弃重试"
            )
            return {
                "current_step": "self_correct_exhausted",
                "retry_count": retry - 1,  # 不再加
                "max_retries_reached": True,
                "messages": [AIMessage(
                    content=f"⚠️ 已重试 {max_retries} 次仍失败，将返回最佳尝试结果。"
                )],
            }

        # 调用 LLM 做诊断
        diagnosis = await _diagnose(state, cfg, model_key)
        logger.info(f"[M7] 第 {retry}/{max_retries} 次自愈诊断: {diagnosis[:80]}...")

        # 关键：把诊断写入 plan_reasoning，让 code_executor 在下一轮 prompt 里看到
        # 同时清掉 code_executed=False，让 dispatcher 重新进入 code 节点
        return {
            "current_step": f"self_correct_attempt_{retry}",
            "retry_count": retry,
            "max_retries_reached": False,
            "code_executed": False,            # 关键：让 _need_code 重新返回 True
            "plan_reasoning": diagnosis,        # 新的修复指令
            "messages": [AIMessage(
                content=f"🔧 第 {retry} 次自愈：{diagnosis[:120]}"
            )],
        }

    return self_correct_node


# ============================================================
# 路由：决定 code 失败后是否进 self_correct
# ============================================================
def route_after_code_with_correction(state: EnterpriseState) -> str:
    """
    替代 m3_tool_dispatcher.route_after_code 的强化版：
    - 代码成功 → 走原来的逻辑（next tool / synth）
    - 代码失败 + 还能重试 → self_correct
    - 代码失败 + 已达上限 → 跳过自愈直接到下一站
    """
    # 代码没跑 / 跑成功 → 走正常路由（用 _need_file 等）
    if state.get("execution_success", False):
        return _normal_after_code(state)

    # 代码失败：判断错误类型
    err_type = state.get("last_error_type", "")
    is_correctable = err_type in {"code_syntax", "code_runtime", "code_gen"}
    if not is_correctable:
        # 非代码错误（如 search_api 失败），不该进 self_correct
        return _normal_after_code(state)

    # 已达上限 → 不再自愈
    if state.get("max_retries_reached", False):
        return _normal_after_code(state)

    retry = state.get("retry_count", 0)
    max_retries = state.get("_cfg_max_retries", 3)  # 实际上读 cfg，但为了纯函数性留个钩子
    # 注意：实际 max_retries 由 self_correct 节点内部判断，这里宽松放过
    return NODE_SELF_CORRECT


def _normal_after_code(state: EnterpriseState) -> str:
    """复用 m3 的路由逻辑，避免重复造轮子。"""
    from enterprise_agent.modules.m3_tool_dispatcher import (
        NODE_FILE,
        NODE_SYNTHESIZER,
        _need_file,
    )
    if _need_file(state):
        return NODE_FILE
    return NODE_SYNTHESIZER


# ============================================================
# 内部辅助
# ============================================================
async def _diagnose(state: EnterpriseState, cfg: Config, model_key: str) -> str:
    """调用 LLM 输出诊断 + 修复指令。失败时返回保守 fallback。"""
    user_query = state.get("user_query", "(无原始任务)")
    last_code = state.get("generated_code", "(无代码)")
    last_error = state.get("last_error", "(无错误信息)")
    err_type = state.get("last_error_type", "unknown")

    user_msg = (
        f"用户任务: {user_query}\n\n"
        f"上一次代码:\n```python\n{last_code}\n```\n\n"
        f"执行错误（类型 {err_type}）:\n{last_error}\n\n"
        f"请输出诊断和修复指令。"
    )

    try:
        llm = await cfg.aget_llm(model_key)
        response = await llm.ainvoke([
            SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
            HumanMessage(content=user_msg),
        ])
        return (
            response.content if isinstance(response.content, str)
            else str(response.content)
        ).strip()
    except Exception as e:
        logger.warning(f"[M7] 诊断 LLM 调用失败: {e}")
        return (
            f"根本原因：{err_type}（详细错误见 stderr）。"
            f"修复指令：根据错误信息调整代码，重新生成。"
        )


__all__ = [
    "NODE_SELF_CORRECT",
    "make_self_correct_node",
    "route_after_code_with_correction",
]
