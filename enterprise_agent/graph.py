"""
================================================================
graph.py — 企业级 Agent 的 LangGraph 装配中心
================================================================

唯一被允许导入所有 M1~M8 模块的文件。

Phase 5 拓扑（新增 M4 重排 + M6 摘要压缩）:
    START
      ↓
    [reset]
      ↓
    [guard_input] → (unsafe) → [reject_input] → END
      ↓ safe
    [router]
      ↓
    [planner]
      ↓ (条件路由)
    [search] → [reranker] →    ⭐ 新增：搜完即重排
                  ↓
              [code?] → [file?] → [summarize_check]   ⭐ 新增：token 阈值检查
                                       ↓ (条件)
                                  [compress] → [synth]   ⭐ 新增：超阈值则压缩
                                       ↓
                                    [synth]
                                       ↓
                                  [guard_output]
                                       ↓ unsafe → [reject_output] → END
                                       ↓ safe → END
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from enterprise_agent.config import Config
from enterprise_agent.modules.m1_guardrails import (
    make_input_guard_node,
    make_output_guard_node,
    make_reject_input_node,
    make_reject_output_node,
    route_after_input_guard,
    route_after_output_guard,
)
from enterprise_agent.modules.m2_router import make_router_node
from enterprise_agent.modules.m3_code_executor import make_code_executor_node
from enterprise_agent.modules.m3_file_tool import make_file_tool_node
from enterprise_agent.modules.m3_search_tool import make_search_tool_node
from enterprise_agent.modules.m3_synthesizer import make_synthesizer_node
from enterprise_agent.modules.m3_task_planner import make_planner_node
from enterprise_agent.modules.m3_tool_dispatcher import (
    NODE_CODE,
    NODE_FILE,
    NODE_PLANNER,
    NODE_SEARCH,
    NODE_SYNTHESIZER,
    route_after_code,
    route_after_file,
    route_after_planner,
    route_after_search,
)
from enterprise_agent.modules.m4_reranker import make_reranker_node
from enterprise_agent.modules.m6_summarizer import (
    make_summarize_check_node,
    make_summarize_compress_node,
    route_after_summarize_check,
)
from enterprise_agent.modules.m7_self_correction import (
    NODE_SELF_CORRECT,
    make_self_correct_node,
    route_after_code_with_correction,
)
from enterprise_agent.state import EnterpriseState, fresh_turn_reset

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

logger = logging.getLogger(__name__)

# 节点名常量
NODE_RESET = "reset_turn_state"
NODE_GUARD_INPUT = "guard_input"
NODE_REJECT_INPUT = "reject_input"
NODE_ROUTER = "router"
NODE_RERANKER = "reranker"
NODE_SUMMARIZE_CHECK = "summarize_check"
NODE_SUMMARIZE_COMPRESS = "summarize_compress"
NODE_GUARD_OUTPUT = "guard_output"
NODE_REJECT_OUTPUT = "reject_output"


# ============================================================
# 入口节点
# ============================================================
async def _reset_turn_state_node(
    state: EnterpriseState,
    config: Optional[RunnableConfig] = None,
) -> dict:
    """图入口：调用 fresh_turn_reset() 清空 per-turn 字段。"""
    return fresh_turn_reset()


# ============================================================
# 公开 API：构建图
# ============================================================
def build_graph_builder(cfg: Config) -> StateGraph:
    """构造尚未 compile 的 StateGraph（11 节点 → 14 节点）。"""
    builder = StateGraph(EnterpriseState)

    # ========== 注册节点 ==========
    builder.add_node(NODE_RESET, _reset_turn_state_node)

    # M1: 输入护栏 + 拒绝
    builder.add_node(NODE_GUARD_INPUT, make_input_guard_node(cfg))
    builder.add_node(NODE_REJECT_INPUT, make_reject_input_node(cfg))

    # M2: 智能路由
    builder.add_node(NODE_ROUTER, make_router_node(cfg))

    # M3: 主流程
    builder.add_node(NODE_PLANNER, make_planner_node(cfg))
    builder.add_node(NODE_SEARCH, make_search_tool_node(cfg))
    builder.add_node(NODE_CODE, make_code_executor_node(cfg))
    builder.add_node(NODE_FILE, make_file_tool_node(cfg))

    # M7: 自愈节点（在 code 之后接入）
    builder.add_node(NODE_SELF_CORRECT, make_self_correct_node(cfg))

    # M4: 重排序（搜完之后）
    builder.add_node(NODE_RERANKER, make_reranker_node(cfg))

    # M6: 摘要 check + compress（synth 之前）
    builder.add_node(NODE_SUMMARIZE_CHECK, make_summarize_check_node(cfg))
    builder.add_node(NODE_SUMMARIZE_COMPRESS, make_summarize_compress_node(cfg))

    # M3: 综合
    builder.add_node(NODE_SYNTHESIZER, make_synthesizer_node(cfg))

    # M1: 输出护栏 + 拒绝
    builder.add_node(NODE_GUARD_OUTPUT, make_output_guard_node(cfg))
    builder.add_node(NODE_REJECT_OUTPUT, make_reject_output_node(cfg))

    # ========== 边 ==========
    builder.add_edge(START, NODE_RESET)
    builder.add_edge(NODE_RESET, NODE_GUARD_INPUT)

    # 输入护栏
    builder.add_conditional_edges(
        NODE_GUARD_INPUT, route_after_input_guard,
        {"router": NODE_ROUTER, "reject_input": NODE_REJECT_INPUT},
    )
    builder.add_edge(NODE_REJECT_INPUT, END)

    # 路由器 → planner
    builder.add_edge(NODE_ROUTER, NODE_PLANNER)

    # planner → 工具链（NODE_SYNTHESIZER 决定值实际跳到 summarize_check）
    builder.add_conditional_edges(
        NODE_PLANNER, route_after_planner,
        {
            NODE_SEARCH: NODE_SEARCH,
            NODE_CODE: NODE_CODE,
            NODE_FILE: NODE_FILE,
            NODE_SYNTHESIZER: NODE_SUMMARIZE_CHECK,
        },
    )

    # search → 强制走 reranker
    builder.add_edge(NODE_SEARCH, NODE_RERANKER)

    # reranker → 用 search 的路由逻辑决定下一站
    builder.add_conditional_edges(
        NODE_RERANKER, route_after_search,
        {
            NODE_CODE: NODE_CODE,
            NODE_FILE: NODE_FILE,
            NODE_SYNTHESIZER: NODE_SUMMARIZE_CHECK,
        },
    )

    # code → M7 强化路由（成功走正常下一站；失败 + 还能重试 → self_correct自愈节点）
    builder.add_conditional_edges(
        NODE_CODE, route_after_code_with_correction,
        {
            NODE_FILE: NODE_FILE,
            NODE_SYNTHESIZER: NODE_SUMMARIZE_CHECK,
            NODE_SELF_CORRECT: NODE_SELF_CORRECT,
        },
    )

    # self_correct → 回到 code 节点重试
    builder.add_edge(NODE_SELF_CORRECT, NODE_CODE)

    # file → 下一站（始终到摘要检查）
    builder.add_conditional_edges(
        NODE_FILE, route_after_file,
        {NODE_SYNTHESIZER: NODE_SUMMARIZE_CHECK},
    )

    # summarize_check → 条件分支
    builder.add_conditional_edges(
        NODE_SUMMARIZE_CHECK, route_after_summarize_check,
        {
            "compress": NODE_SUMMARIZE_COMPRESS,
            "skip": NODE_SYNTHESIZER,
        },
    )
    builder.add_edge(NODE_SUMMARIZE_COMPRESS, NODE_SYNTHESIZER)

    # synth → 输出护栏
    builder.add_edge(NODE_SYNTHESIZER, NODE_GUARD_OUTPUT)

    # 输出护栏
    builder.add_conditional_edges(
        NODE_GUARD_OUTPUT, route_after_output_guard,
        {"passthrough": END, "reject_output": NODE_REJECT_OUTPUT},
    )
    builder.add_edge(NODE_REJECT_OUTPUT, END)

    logger.info(
        "[graph] StateGraph(Phase 5) 构建完成: "
        f"reset → guard_in → router → planner → "
        f"[search→{NODE_RERANKER}|code|file] → "
        f"summarize_check → [compress?] → synth → guard_out"
    )
    return builder


def compile_graph(cfg: Config, checkpointer: "BaseCheckpointSaver | None" = None):
    """构造并编译图。"""
    builder = build_graph_builder(cfg)
    if checkpointer is None:
        return builder.compile()
    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "NODE_RESET",
    "NODE_GUARD_INPUT",
    "NODE_REJECT_INPUT",
    "NODE_ROUTER",
    "NODE_PLANNER",
    "NODE_SEARCH",
    "NODE_CODE",
    "NODE_FILE",
    "NODE_RERANKER",
    "NODE_SELF_CORRECT",
    "NODE_SUMMARIZE_CHECK",
    "NODE_SUMMARIZE_COMPRESS",
    "NODE_SYNTHESIZER",
    "NODE_GUARD_OUTPUT",
    "NODE_REJECT_OUTPUT",
    "build_graph_builder",
    "compile_graph",
]
