"""
================================================================
m8_streaming.py — Module 8: Token 级全链路流式
================================================================

职责：把 LangGraph 的 graph.astream(stream_mode="messages") 事件流，
归一化成简单的 (event_type, content) 元组，供 CLI / Web UI 实时渲染。

为什么不直接用 astream_events?
- astream_events 事件粒度太细（每个 channel write 都触发），过滤复杂
- astream(stream_mode="messages") 直接给 (chunk, metadata) 元组，
  专为 token 级流式设计，更轻量

事件类型:
    ("token", str)   - LLM 生成的单个 token / chunk（按需要节点过滤）
    ("node", str)    - 节点切换标记（用于 CLI 进度提示）
    ("done", None)   - 流式结束

设计要点：
1. 节点白名单：只对 synthesizer 的 token 流向用户输出（其它节点的 LLM 调用是内部用，过滤掉）
2. 严格异步：输入异步迭代器，输出异步迭代器
3. 首字延迟（TTFT）：依赖图本身的执行链路，本模块只做透传
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Iterable, Optional

logger = logging.getLogger(__name__)


# 默认对外可见的"用户答案"节点（synthesizer 是最终回答的来源）
DEFAULT_USER_FACING_NODES = frozenset({"synthesizer"})


async def stream_graph(
    graph,
    initial_state: dict | None,
    config: dict,
    *,
    user_facing_nodes: Optional[Iterable[str]] = None,
    include_node_transitions: bool = True,
) -> AsyncIterator[tuple[str, Any]]:
    """
    以异步迭代器方式驱动 graph.astream，并把事件归一化为
    (event_type, payload) 元组。

    Args:
        graph: 已编译的 LangGraph
        initial_state: 初始 state（首轮用 create_initial_state 的输出；
                       后续轮次只 push 新 messages）
        config: LangGraph 调用 config，含 thread_id
        user_facing_nodes: 哪些节点的 LLM token 要往用户那边推。默认只 synthesizer。
        include_node_transitions: 是否额外发出 ("node", node_name) 事件。

    Yields:
        ("token", str)  -- LLM token chunk（仅来自 user_facing_nodes）
        ("node",  str)  -- 节点切换提示
        ("done",  None) -- 流式结束
    """
    facing = frozenset(user_facing_nodes) if user_facing_nodes else DEFAULT_USER_FACING_NODES
    last_node: str | None = None
    # Track streamed char count per node to detect duplicate full-message writes.
    # LangGraph emits the synthesizer message both from LLM callbacks (during
    # ainvoke) and again when the AIMessage is written to state. The state-write
    # event duplicates the already-streamed content, so we skip it.
    streamed_len: dict[str, int] = {}

    async for stream_mode, payload in graph.astream(
        initial_state,
        config=config,
        stream_mode=["messages", "updates"],
    ):
        if stream_mode == "messages":
            # payload = (AIMessageChunk, metadata_dict)
            chunk, metadata = payload
            node_name = metadata.get("langgraph_node", "")

            # 节点切换通知
            if include_node_transitions and node_name and node_name != last_node:
                last_node = node_name
                yield ("node", node_name)

            # 只把"用户可见节点"的 token 推到用户
            if node_name in facing:
                content = getattr(chunk, "content", "")
                if isinstance(content, str) and content:
                    already = streamed_len.get(node_name, 0)
                    # Skip if this single chunk exactly equals all content already
                    # streamed for this node — that is the state-write duplicate.
                    if already > 0 and len(content) == already:
                        continue
                    streamed_len[node_name] = already + len(content)
                    yield ("token", content)

        elif stream_mode == "updates":
            # payload = {node_name: {field: value, ...}}
            for node_name, _output in payload.items():
                if include_node_transitions and node_name != last_node:
                    last_node = node_name
                    yield ("node", node_name)

    yield ("done", None)


# ============================================================
# 同步消费助手（CLI / 测试常用）
# ============================================================
async def collect_stream(
    graph,
    initial_state: dict | None,
    config: dict,
    *,
    user_facing_nodes: Optional[Iterable[str]] = None,
) -> dict:
    """
    把整个流式结果合并：返回拼接后的 token 字符串、节点序列、是否完成。
    主要给单测用，也可在不需要实时 UI 的场景里用。
    """
    tokens: list[str] = []
    nodes: list[str] = []
    done = False

    async for ev_type, payload in stream_graph(
        graph, initial_state, config,
        user_facing_nodes=user_facing_nodes,
    ):
        if ev_type == "token":
            tokens.append(payload)
        elif ev_type == "node":
            nodes.append(payload)
        elif ev_type == "done":
            done = True

    return {
        "answer": "".join(tokens),
        "node_sequence": nodes,
        "done": done,
    }


__all__ = [
    "stream_graph",
    "collect_stream",
    "DEFAULT_USER_FACING_NODES",
]
