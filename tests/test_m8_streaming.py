"""
================================================================
test_m8_streaming.py
================================================================

M8 流式输出节点单测：用 fake graph 模拟 astream 行为。

覆盖：
1. user_facing_nodes 默认只过滤 synthesizer
2. 节点切换事件 ("node", name) 正确发出
3. token 事件仅来自白名单节点
4. 流式结束时发出 ("done", None)
5. collect_stream 能把所有 token 拼接
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import AsyncIterator
from unittest.mock import MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.modules.m8_streaming import (
    DEFAULT_USER_FACING_NODES,
    collect_stream,
    stream_graph,
)


# ============================================================
# Fake graph：模拟 astream 行为
# ============================================================
class _FakeGraph:
    """伪造 graph.astream(stream_mode=...) 输出指定的事件序列。"""
    def __init__(self, events: list):
        self._events = events

    def astream(self, *args, **kwargs):
        events = self._events
        async def gen():
            for ev in events:
                yield ev
        return gen()


def _make_chunk(content: str):
    chunk = MagicMock()
    chunk.content = content
    return chunk


# ============================================================
# stream_graph 行为
# ============================================================
class TestStreamGraph:
    @pytest.mark.asyncio
    async def test_synthesizer_tokens_passed_through(self):
        """synthesizer 节点的 token 应被推给用户。"""
        events = [
            ("messages", (_make_chunk("Hello"), {"langgraph_node": "synthesizer"})),
            ("messages", (_make_chunk(" World"), {"langgraph_node": "synthesizer"})),
        ]
        graph = _FakeGraph(events)
        out = []
        async for ev in stream_graph(graph, None, {}):
            out.append(ev)

        # 应包含两个 token 事件 + done
        token_events = [e for e in out if e[0] == "token"]
        assert len(token_events) == 2
        assert token_events[0][1] == "Hello"
        assert token_events[1][1] == " World"
        # 末尾必有 done
        assert out[-1] == ("done", None)

    @pytest.mark.asyncio
    async def test_internal_node_tokens_filtered(self):
        """内部节点（如 router / planner）的 token 不应推给用户。"""
        events = [
            ("messages", (_make_chunk("internal"), {"langgraph_node": "router"})),
            ("messages", (_make_chunk("plan"), {"langgraph_node": "task_planner"})),
            ("messages", (_make_chunk("answer"), {"langgraph_node": "synthesizer"})),
        ]
        graph = _FakeGraph(events)

        tokens = []
        async for ev_type, payload in stream_graph(graph, None, {}):
            if ev_type == "token":
                tokens.append(payload)

        # 仅 synthesizer 的 token 出现
        assert tokens == ["answer"]

    @pytest.mark.asyncio
    async def test_node_transitions_emitted(self):
        """节点切换应发出 ("node", name) 事件。"""
        events = [
            ("updates", {"router": {"selected_model": "gpt-4o-mini"}}),
            ("updates", {"task_planner": {"tools_needed": ["code"]}}),
            ("updates", {"synthesizer": {"final_answer": "x"}}),
        ]
        graph = _FakeGraph(events)

        nodes = []
        async for ev_type, payload in stream_graph(graph, None, {}):
            if ev_type == "node":
                nodes.append(payload)

        assert "router" in nodes
        assert "task_planner" in nodes
        assert "synthesizer" in nodes

    @pytest.mark.asyncio
    async def test_node_transitions_can_be_disabled(self):
        events = [
            ("updates", {"router": {"x": 1}}),
            ("updates", {"synthesizer": {"y": 2}}),
        ]
        graph = _FakeGraph(events)
        out = []
        async for ev in stream_graph(graph, None, {}, include_node_transitions=False):
            out.append(ev)

        # 仅 done 一个事件
        node_events = [e for e in out if e[0] == "node"]
        assert len(node_events) == 0

    @pytest.mark.asyncio
    async def test_custom_user_facing_nodes(self):
        """允许用户指定其它节点为 user-facing。"""
        events = [
            ("messages", (_make_chunk("X"), {"langgraph_node": "router"})),
            ("messages", (_make_chunk("Y"), {"langgraph_node": "synthesizer"})),
        ]
        graph = _FakeGraph(events)
        tokens = []
        async for ev_type, payload in stream_graph(
            graph, None, {}, user_facing_nodes=["router", "synthesizer"],
        ):
            if ev_type == "token":
                tokens.append(payload)
        assert "X" in tokens
        assert "Y" in tokens


# ============================================================
# collect_stream 助手
# ============================================================
class TestCollectStream:
    @pytest.mark.asyncio
    async def test_concatenates_tokens(self):
        events = [
            ("messages", (_make_chunk("Hel"), {"langgraph_node": "synthesizer"})),
            ("messages", (_make_chunk("lo "), {"langgraph_node": "synthesizer"})),
            ("messages", (_make_chunk("世界"), {"langgraph_node": "synthesizer"})),
        ]
        graph = _FakeGraph(events)
        result = await collect_stream(graph, None, {})
        assert result["answer"] == "Hello 世界"
        assert result["done"] is True


# ============================================================
# 默认配置
# ============================================================
class TestDefaults:
    def test_default_facing_nodes_includes_synthesizer(self):
        assert "synthesizer" in DEFAULT_USER_FACING_NODES


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
