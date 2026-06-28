"""
================================================================
test_m3_tool_dispatcher.py
================================================================

路由函数纯逻辑测试，无需 LLM、无需 I/O。
覆盖：
- planner 出口的 4 种路由分支（search / code / file / synth）
- search 出口的 3 种分支
- code 出口的 2 种分支
- file 出口的 1 种分支
- 已执行过的工具不会被重复路由
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.modules.m3_tool_dispatcher import (
    NODE_CODE,
    NODE_FILE,
    NODE_SEARCH,
    NODE_SYNTHESIZER,
    route_after_code,
    route_after_file,
    route_after_planner,
    route_after_search,
)


def _make_state(**kwargs) -> dict:
    """轻量 state 工厂：默认所有标志位 False。"""
    base = {
        "tools_needed": [],
        "search_executed": False,
        "code_executed": False,
        "file_op_success": False,
    }
    base.update(kwargs)
    return base


# ============================================================
# route_after_planner
# ============================================================
class TestRouteAfterPlanner:
    def test_no_tools_routes_to_synthesizer(self):
        assert route_after_planner(_make_state(tools_needed=[])) == NODE_SYNTHESIZER

    def test_only_search_routes_to_search(self):
        assert route_after_planner(_make_state(tools_needed=["search"])) == NODE_SEARCH

    def test_only_code_routes_to_code(self):
        assert route_after_planner(_make_state(tools_needed=["code"])) == NODE_CODE

    def test_only_file_routes_to_file(self):
        assert route_after_planner(_make_state(tools_needed=["file"])) == NODE_FILE

    def test_search_priority_over_code(self):
        """同时需要 search 和 code，先去 search。"""
        s = _make_state(tools_needed=["search", "code"])
        assert route_after_planner(s) == NODE_SEARCH

    def test_search_priority_over_file(self):
        s = _make_state(tools_needed=["search", "file"])
        assert route_after_planner(s) == NODE_SEARCH

    def test_code_priority_over_file_when_no_search(self):
        s = _make_state(tools_needed=["code", "file"])
        assert route_after_planner(s) == NODE_CODE


# ============================================================
# route_after_search
# ============================================================
class TestRouteAfterSearch:
    def test_done_only_search_routes_to_synth(self):
        s = _make_state(tools_needed=["search"], search_executed=True)
        assert route_after_search(s) == NODE_SYNTHESIZER

    def test_search_done_then_code(self):
        s = _make_state(tools_needed=["search", "code"], search_executed=True)
        assert route_after_search(s) == NODE_CODE

    def test_search_done_then_file(self):
        s = _make_state(tools_needed=["search", "file"], search_executed=True)
        assert route_after_search(s) == NODE_FILE


# ============================================================
# route_after_code
# ============================================================
class TestRouteAfterCode:
    def test_code_done_then_synth(self):
        s = _make_state(tools_needed=["code"], code_executed=True)
        assert route_after_code(s) == NODE_SYNTHESIZER

    def test_code_done_then_file(self):
        s = _make_state(tools_needed=["code", "file"], code_executed=True)
        assert route_after_code(s) == NODE_FILE


# ============================================================
# route_after_file
# ============================================================
class TestRouteAfterFile:
    def test_file_always_to_synth(self):
        # file 节点永远是工具链最后一站
        s = _make_state(tools_needed=["file"], file_op_success=True)
        assert route_after_file(s) == NODE_SYNTHESIZER


# ============================================================
# 防重复执行
# ============================================================
class TestNoRepeatExecution:
    def test_already_executed_search_not_routed_again(self):
        """已经跑过 search 后，route_after_planner 不该再返回 search。"""
        s = _make_state(tools_needed=["search", "code"], search_executed=True)
        assert route_after_planner(s) == NODE_CODE


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
