"""
================================================================
m3_tool_dispatcher.py — Module 3.B: 工具调度路由
================================================================

职责：图的条件路由函数集合。
- 不是节点（不修改 state），仅用于 conditional_edges 决定下一步走哪个节点
- planner 产出 tools_needed 后，由这里的路由函数决定调用顺序
- 通过 search_executed / code_executed / file_op_success 等标志位判断"是否已跑过"

设计要点：
1. 路由函数都是普通 def（同步），LangGraph 不要求条件边异步
2. 顺序：search → code → file → synthesizer（线性，先跑哪个无副作用）
3. 跳过策略：tools_needed 里没有的工具直接跳过下一个

说明：本模块在 Phase 3 提供线性顺序路由；Phase 6 接入 M7 自愈时会扩展为支持回环。
"""

from __future__ import annotations

from enterprise_agent.state import EnterpriseState

# ============================================================
# 节点名常量（避免硬编码字符串散落）
# ============================================================
NODE_PLANNER = "task_planner"
NODE_SEARCH = "search_tool"
NODE_CODE = "code_executor"
NODE_FILE = "file_tool"
NODE_SYNTHESIZER = "synthesizer"


# ============================================================
# 工具状态判定 helper
# ============================================================
def _need_search(state: EnterpriseState) -> bool:
    """是否需要跑 search 节点（在 tools_needed 中且尚未执行过）。"""
    return ("search" in state.get("tools_needed", [])
            and not state.get("search_executed", False))


def _need_code(state: EnterpriseState) -> bool:
    return ("code" in state.get("tools_needed", [])
            and not state.get("code_executed", False))


def _need_file(state: EnterpriseState) -> bool:
    return ("file" in state.get("tools_needed", [])
            and not state.get("file_op_success", False))


# ============================================================
# 条件路由：planner → 下一节点
# ============================================================
def route_after_planner(state: EnterpriseState) -> str:
    """
    planner 完成后调度第一个工具。
    顺序：search → code → file → synthesizer

    返回的字符串必须是 graph 中已注册的节点名。
    """
    if _need_search(state):
        return NODE_SEARCH
    if _need_code(state):
        return NODE_CODE
    if _need_file(state):
        return NODE_FILE
    return NODE_SYNTHESIZER


# ============================================================
# 条件路由：search → 下一节点
# ============================================================
def route_after_search(state: EnterpriseState) -> str:
    """search 完成后接力到 code / file / synthesizer。"""
    if _need_code(state):
        return NODE_CODE
    if _need_file(state):
        return NODE_FILE
    return NODE_SYNTHESIZER


# ============================================================
# 条件路由：code → 下一节点
# ============================================================
def route_after_code(state: EnterpriseState) -> str:
    """code 完成后接力到 file / synthesizer（Phase 6 会扩展自愈分支）。"""
    if _need_file(state):
        return NODE_FILE
    return NODE_SYNTHESIZER


# ============================================================
# 条件路由：file → 下一节点
# ============================================================
def route_after_file(state: EnterpriseState) -> str:
    """file 完成后必然进 synthesizer。"""
    return NODE_SYNTHESIZER


__all__ = [
    "NODE_PLANNER",
    "NODE_SEARCH",
    "NODE_CODE",
    "NODE_FILE",
    "NODE_SYNTHESIZER",
    "route_after_planner",
    "route_after_search",
    "route_after_code",
    "route_after_file",
]
