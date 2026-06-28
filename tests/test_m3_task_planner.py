"""
================================================================
test_m3_task_planner.py
================================================================

规划器单测：mock LLM 返回不同形态的 JSON 并验证解析。

覆盖:
1. 标准 JSON 输出 → 字段全部正确解析
2. ```json ... ``` 围栏 → 仍能解析
3. 解析失败 → 走 fallback plan
4. messages 为空时的兜底（last_error_type = planner_input）
5. 多工具组合
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage

from enterprise_agent.config import Config
from enterprise_agent.modules.m3_task_planner import (
    _parse_plan_json,
    make_planner_node,
)


# ============================================================
# fixtures / helpers
# ============================================================
def _make_mock_llm(content: str):
    fake = MagicMock()
    fake.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=fake)
    return llm


@pytest.fixture
def patch_llm(monkeypatch):
    def _patch(content: str):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            return _make_mock_llm(content)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


@pytest.fixture
def cfg() -> Config:
    return Config()


# ============================================================
# JSON 解析（纯函数）
# ============================================================
class TestParsePlanJson:
    def test_standard_json(self):
        raw = '{"tools_needed": ["code"], "reasoning": "ok"}'
        out = _parse_plan_json(raw)
        assert out["tools_needed"] == ["code"]
        assert out["reasoning"] == "ok"

    def test_with_markdown_fence(self):
        raw = '```json\n{"tools_needed": ["search"]}\n```'
        out = _parse_plan_json(raw)
        assert out["tools_needed"] == ["search"]

    def test_with_extra_prose(self):
        """LLM 偶尔在 JSON 前后多说话，应能容忍。"""
        raw = 'Here is the plan:\n{"tools_needed": ["code"]}\n— done.'
        out = _parse_plan_json(raw)
        assert out["tools_needed"] == ["code"]

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError):
            _parse_plan_json("not a json at all")


# ============================================================
# 节点级行为
# ============================================================
class TestPlannerNode:
    @pytest.mark.asyncio
    async def test_planner_extracts_user_query_from_messages(self, cfg, patch_llm):
        patch_llm(
            '{"user_intent": "x", "tools_needed": ["code"], '
            '"execution_plan": [], "reasoning": "r", "search_keywords": []}'
        )
        node = make_planner_node(cfg)
        out = await node(
            {"messages": [HumanMessage(content="写个二分查找")]},
            {},
        )
        assert out["user_query"] == "写个二分查找"
        assert out["tools_needed"] == ["code"]
        assert out["current_step"] == "planned"

    @pytest.mark.asyncio
    async def test_planner_records_search_keywords(self, cfg, patch_llm):
        patch_llm('{"tools_needed": ["search"], "search_keywords": ["FastAPI", "中间件"]}')
        node = make_planner_node(cfg)
        out = await node(
            {"messages": [HumanMessage(content="查 FastAPI 中间件")]},
            {},
        )
        assert out["search_keywords"] == ["FastAPI", "中间件"]

    @pytest.mark.asyncio
    async def test_planner_falls_back_on_invalid_llm_output(self, cfg, patch_llm):
        """LLM 返回乱七八糟的字符串时，应触发 fallback。"""
        patch_llm("HAHA I'M NOT JSON")
        node = make_planner_node(cfg)
        out = await node(
            {"messages": [HumanMessage(content="任务 X")]},
            {},
        )
        # fallback 默认两个工具都跑
        assert "search" in out["tools_needed"]
        assert "code" in out["tools_needed"]
        assert "降级" in out["plan_reasoning"]

    @pytest.mark.asyncio
    async def test_planner_handles_empty_messages(self, cfg, patch_llm):
        patch_llm("anything")
        node = make_planner_node(cfg)
        out = await node({"messages": []}, {})
        assert out["current_step"] == "plan_failed"
        assert out["last_error_type"] == "planner_input"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
