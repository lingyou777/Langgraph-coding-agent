"""
================================================================
enterprise_agent.state
================================================================

EnterpriseState — 企业级 Agent 的中央状态容器。

设计原则：
1. TypedDict + total=False —— 所有字段可选，避免初始化样板代码
2. add_messages reducer —— LangGraph 内置的消息合并器，支持去重和追加
3. 字段分组明确 —— 按 8 大模块划分，便于阅读和维护
4. 无业务逻辑 —— 这里只声明状态形状，所有读写在节点内完成

LangGraph 状态合并规则：
- 有 reducer 的字段：调用 reducer 函数合并（如 add_messages 自动追加）
- 无 reducer 的字段：完全覆盖（last-write-wins）

跨轮（multi-turn）注意事项：
- checkpointer 会持久化上一轮所有字段
- 新一轮如果只 push 新消息，其它字段会保留旧值（污染下游判定）
- 必须在每轮入口节点调用 fresh_turn_reset() 显式重置 per-turn 字段
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class EnterpriseState(TypedDict, total=False):
    """企业级智能编程助手的全局状态。"""

    # ============================================================
    # 核心对话历史（LangGraph 标准字段）
    # ============================================================
    # add_messages reducer：自动追加新消息，支持 RemoveMessage 删除
    messages: Annotated[list[BaseMessage], add_messages]

    # ============================================================
    # M1: 安全护栏
    # ============================================================
    input_safe: bool                    # True 表示输入通过护栏
    input_violation_type: str           # "prompt_injection" | "malicious_code" | "offensive" | ""
    input_violation_detail: str         # 命中的具体规则或 LLM 判定理由
    output_safe: bool                   # True 表示输出通过护栏
    output_violation_type: str          # 输出端违规类型
    need_regenerate: bool               # 输出违规时标记需重新生成

    # ============================================================
    # M2: 智能路由
    # ============================================================
    complexity: str                     # "simple" | "complex"
    complexity_reasoning: str           # 路由的判定理由（可解释性）
    selected_model: str                 # "gpt-4o-mini" | "gpt-4o"
    estimated_cost: float               # 当前轮预估成本（美元）

    # ============================================================
    # M3: 任务规划与工具调度
    # ============================================================
    user_query: str                     # 用户原始输入（去除历史）
    execution_plan: list[dict]          # [{step, action, params, expected_output}, ...]
    tools_needed: list[str]             # ["search", "code", "file"]
    plan_reasoning: str                 # 规划时的思考过程

    # ============================================================
    # M3: 搜索工具
    # ============================================================
    search_keywords: list[str]                  # LLM 提取的搜索关键词列表
    raw_search_documents: list[dict[str, Any]]  # Tavily 原始返回 [{title, content, url, score}, ...]
    search_executed: bool                       # 是否实际执行过搜索

    # ============================================================
    # M3: 代码执行
    # ============================================================
    generated_code: str                 # LLM 生成的 Python 代码
    code_language: str                  # "python" | "bash" | ...，留扩展
    execution_output: str               # stdout
    execution_error: str                # stderr 或异常信息
    execution_success: bool             # 代码是否运行成功
    execution_artifacts: list[str]      # 生成的文件路径（图片、CSV等）
    code_executed: bool                 # 是否实际执行过代码

    # ============================================================
    # M3: 文件操作
    # ============================================================
    file_read_path: str                 # 用户指定要读的文件
    file_read_content: str              # 读到的内容
    file_write_path: str                # 写出文件的路径
    file_write_content: str             # 准备写入的内容
    file_op_success: bool               # 文件操作是否成功

    # ============================================================
    # M4: RAG重排
    # ============================================================
    reranked_documents: list[dict[str, Any]]  # BGE 重排后的 Top-K 文档
    rerank_scores: list[float]                # 对应的相关性分数
    rerank_skipped: bool                      # True 表示跳过了重排（降级或文档不足）

    # ============================================================
    # M6: 记忆压缩
    # ============================================================
    summary_history: str                # 历史对话的压缩摘要
    token_count: int                    # 当前 messages 的预估 token 数
    summary_needed: bool                # 是否需要触发压缩

    # ============================================================
    # M7: 自愈循环
    # ============================================================
    retry_count: int                    # 当前节点已重试次数
    last_error: str                     # 上次错误的完整信息
    last_error_type: str                # "search_api" | "code_runtime" | "code_syntax" | "tool_call"
    max_retries_reached: bool           # True 表示重试已达上限，需降级

    # ============================================================
    # 元数据 / 路由信号
    # ============================================================
    current_step: str                   # 当前节点名（调试用）
    final_answer: str                   # 最终交付给用户的回答（含代码、结果、解释）
    turn_number: int                    # 当前是第几轮对话
    thread_id: str                      # 会话线程 ID（与 checkpointer 配合）
    timestamp_start: str                # 本轮开始的 ISO 时间戳


# ============================================================
# 每轮重置工厂（关键：解决跨轮 stale 状态污染）
# ============================================================
# 跨轮（multi-turn）字段分类:
#
#   ✅ 必须保留（跨轮持久化）:
#       - messages         （add_messages reducer 自动管理）
#       - summary_history  （历史摘要，M6 跨轮压缩成果）
#       - turn_number      （递增计数器）
#       - thread_id        （会话标识）
#
#   ❌ 必须重置（per-turn 状态，避免污染）:
#       - 所有 M1 护栏标志位
#       - 所有 M2 路由结果
#       - 所有 M3 任务规划/工具执行结果
#       - 所有 M4 重排结果
#       - 所有 M7 自愈计数器
#       - current_step / final_answer
# ============================================================

#  每轮必须重置的 per-turn 字段集合（白名单）。
#  集中定义在此处，方便审查和未来扩展时不漏字段。
PER_TURN_FIELDS: tuple[str, ...] = (
    # M1 护栏
    "input_safe",
    "input_violation_type",
    "input_violation_detail",
    "output_safe",
    "output_violation_type",
    "need_regenerate",
    # M2 路由
    "complexity",
    "complexity_reasoning",
    "selected_model",
    "estimated_cost",
    # M3 任务规划
    "user_query",
    "execution_plan",
    "tools_needed",
    "plan_reasoning",
    # M3 搜索
    "search_keywords",
    "raw_search_documents",
    "search_executed",
    # M3 代码执行
    "generated_code",
    "code_language",
    "execution_output",
    "execution_error",
    "execution_success",
    "execution_artifacts",
    "code_executed",
    # M3 文件操作
    "file_read_path",
    "file_read_content",
    "file_write_path",
    "file_write_content",
    "file_op_success",
    # M4 重排
    "reranked_documents",
    "rerank_scores",
    "rerank_skipped",
    # M6 摘要触发器（注意：summary_history 本身不重置）
    "token_count",
    "summary_needed",
    # M7 自愈
    "retry_count",
    "last_error",
    "last_error_type",
    "max_retries_reached",
    # 元数据/路由信号
    "current_step",
    "final_answer",
)

#: 跨轮保留字段（黑名单，fresh_turn_reset 不会动这些）
CROSS_TURN_FIELDS: tuple[str, ...] = (
    "messages",
    "summary_history",
    "turn_number",
    "thread_id",
    "timestamp_start",
)


def fresh_turn_reset() -> dict[str, Any]:
    """
    返回一个 dict：包含所有 per-turn 字段的"干净初值"。

    使用场景:
        在 LangGraph 图的入口节点（reset_turn_state_node）调用，
        确保每一轮对话开始时，per-turn 状态全部清零，避免上一轮的
        search_executed=True 等脏标志影响本轮判定。

    设计要点:
        - 仅重置 PER_TURN_FIELDS 中的字段
        - 完全不触碰 CROSS_TURN_FIELDS（messages/summary 等需要跨轮持久化）
        - 所有字段给"中性默认值"：bool→False/True、list→[]、str→""、int→0

    示例:
        async def reset_turn_state_node(state, config):
            return fresh_turn_reset()
    """
    return {
        # M1 - 默认安全（待护栏节点判定）
        "input_safe": True,
        "input_violation_type": "",
        "input_violation_detail": "",
        "output_safe": True,
        "output_violation_type": "",
        "need_regenerate": False,
        # M2
        "complexity": "",
        "complexity_reasoning": "",
        "selected_model": "gpt-4o-mini",
        "estimated_cost": 0.0,
        # M3 任务规划
        "user_query": "",
        "execution_plan": [],
        "tools_needed": [],
        "plan_reasoning": "",
        # M3 搜索
        "search_keywords": [],
        "raw_search_documents": [],
        "search_executed": False,
        # M3 代码执行
        "generated_code": "",
        "code_language": "python",
        "execution_output": "",
        "execution_error": "",
        "execution_success": False,
        "execution_artifacts": [],
        "code_executed": False,
        # M3 文件操作
        "file_read_path": "",
        "file_read_content": "",
        "file_write_path": "",
        "file_write_content": "",
        "file_op_success": False,
        # M4 重排
        "reranked_documents": [],
        "rerank_scores": [],
        "rerank_skipped": False,
        # M6
        "token_count": 0,
        "summary_needed": False,
        # M7
        "retry_count": 0,
        "last_error": "",
        "last_error_type": "",
        "max_retries_reached": False,
        # 元数据/路由
        "current_step": "turn_reset",
        "final_answer": "",
    }


# ============================================================
# 工厂函数：创建初始状态（仅第 1 轮）
# ============================================================
def create_initial_state(user_input: str, thread_id: str = "default", turn: int = 1) -> dict[str, Any]:
    """
    创建一个干净的初始状态字典（仅供首轮调用）。

    多轮对话约定:
        - 第 1 轮:        graph.ainvoke(create_initial_state(input, thread_id))
        - 第 2 轮及之后:  graph.ainvoke({"messages": [HumanMessage(input)]}, config={...})
                       入口节点 reset_turn_state_node 会自动调用 fresh_turn_reset()
                       清除上轮 stale 状态。

    返回的 dict 字段说明:
        - 所有 PER_TURN_FIELDS 设为干净初值
        - messages 含一条用户消息
        - summary_history 为空（首轮还没有历史）
        - thread_id / turn_number / timestamp_start 为本轮元数据
    """
    from datetime import datetime, timezone
    from langchain_core.messages import HumanMessage

    base = fresh_turn_reset()
    # 首轮专属字段
    base["messages"] = [HumanMessage(content=user_input)]
    base["user_query"] = user_input
    base["summary_history"] = ""
    base["thread_id"] = thread_id
    base["turn_number"] = turn
    base["timestamp_start"] = datetime.now(timezone.utc).isoformat()
    return base


__all__ = [
    "EnterpriseState",
    "PER_TURN_FIELDS",
    "CROSS_TURN_FIELDS",
    "fresh_turn_reset",
    "create_initial_state",
]
