"""
================================================================
test_m7_self_correction.py
================================================================

M7 自愈节点单测：
1. 诊断节点：retry_count 递增、写入 plan_reasoning、重置 code_executed
2. 超上限：设置 max_retries_reached
3. LLM 失败：fallback 仍能产出诊断
4. 路由函数：成功/失败/达上限 三种分支
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config
from enterprise_agent.modules.m3_tool_dispatcher import NODE_FILE, NODE_SYNTHESIZER
from enterprise_agent.modules.m7_self_correction import (
    NODE_SELF_CORRECT,
    make_self_correct_node,
    route_after_code_with_correction,
)


def _make_mock_llm(content: str, raise_exc=None):
    fake = MagicMock()
    fake.content = content
    llm = MagicMock()
    if raise_exc:
        llm.ainvoke = AsyncMock(side_effect=raise_exc)
    else:
        llm.ainvoke = AsyncMock(return_value=fake)
    return llm


@pytest.fixture
def cfg() -> Config:
    cfg = Config()
    cfg.correction_max_retries = 3
    return cfg


@pytest.fixture
def patch_llm(monkeypatch):
    def _patch(content="根本原因：x。修复指令：y。", raise_exc=None):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            return _make_mock_llm(content, raise_exc=raise_exc)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


# ============================================================
# 自愈节点
# ============================================================
class TestSelfCorrectNode:
    @pytest.mark.asyncio
    async def test_first_retry_increments_counter(self, cfg, patch_llm):
        patch_llm("修复指令：导入 numpy")
        node = make_self_correct_node(cfg)
        out = await node({
            "retry_count": 0,
            "execution_success": False,
            "last_error": "NameError: numpy not defined",
            "last_error_type": "code_runtime",
            "generated_code": "numpy.array([1,2,3])",
            "user_query": "用 numpy 算个数组",
        }, {})

        assert out["retry_count"] == 1
        assert out["max_retries_reached"] is False
        assert out["code_executed"] is False  # 关键：让 dispatcher 重新进 code
        assert "修复指令" in out["plan_reasoning"]

    @pytest.mark.asyncio
    async def test_exceeds_max_retries_sets_flag(self, cfg, patch_llm):
        patch_llm()
        cfg.correction_max_retries = 2
        node = make_self_correct_node(cfg)
        out = await node({
            "retry_count": 2,  # 已经试过 2 次，再 +1 = 3 > 2
            "last_error": "x",
            "last_error_type": "code_runtime",
        }, {})

        assert out["max_retries_reached"] is True
        # retry_count 不再递增
        assert out["retry_count"] == 2
        # 不重新进 code
        assert "code_executed" not in out

    @pytest.mark.asyncio
    async def test_llm_failure_uses_fallback(self, cfg, patch_llm):
        patch_llm(raise_exc=RuntimeError("API down"))
        node = make_self_correct_node(cfg)
        out = await node({
            "retry_count": 0,
            "last_error": "SyntaxError",
            "last_error_type": "code_syntax",
        }, {})

        # 即使诊断 LLM 失败，仍应推进流程
        assert out["retry_count"] == 1
        assert out["code_executed"] is False
        assert "修复指令" in out["plan_reasoning"]


# ============================================================
# 路由函数
# ============================================================
class TestRoutingAfterCode:
    def test_success_routes_to_next_tool(self):
        """代码成功 → 不进自愈，走正常路由。"""
        state = {
            "execution_success": True,
            "tools_needed": ["code", "file"],
            "code_executed": True,
            "file_op_success": False,
        }
        assert route_after_code_with_correction(state) == NODE_FILE

    def test_success_no_more_tools_routes_to_synth(self):
        state = {
            "execution_success": True,
            "tools_needed": ["code"],
            "code_executed": True,
        }
        assert route_after_code_with_correction(state) == NODE_SYNTHESIZER

    def test_code_runtime_failure_routes_to_self_correct(self):
        state = {
            "execution_success": False,
            "last_error_type": "code_runtime",
            "max_retries_reached": False,
            "tools_needed": ["code"],
        }
        assert route_after_code_with_correction(state) == NODE_SELF_CORRECT

    def test_code_syntax_failure_routes_to_self_correct(self):
        state = {
            "execution_success": False,
            "last_error_type": "code_syntax",
            "max_retries_reached": False,
            "tools_needed": ["code"],
        }
        assert route_after_code_with_correction(state) == NODE_SELF_CORRECT

    def test_max_retries_reached_skips_self_correct(self):
        """已达上限 → 直接跳到下一站，避免无限循环。"""
        state = {
            "execution_success": False,
            "last_error_type": "code_runtime",
            "max_retries_reached": True,
            "tools_needed": ["code"],
        }
        assert route_after_code_with_correction(state) == NODE_SYNTHESIZER

    def test_non_code_error_skips_self_correct(self):
        """搜索 API 失败等非代码错误不该走 self_correct。"""
        state = {
            "execution_success": False,
            "last_error_type": "search_api",
            "max_retries_reached": False,
            "tools_needed": ["code"],
        }
        assert route_after_code_with_correction(state) == NODE_SYNTHESIZER


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
