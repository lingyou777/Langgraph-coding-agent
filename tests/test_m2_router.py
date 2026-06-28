"""
================================================================
test_m2_router.py
================================================================

M2 智能路由单测：
- 简单任务 → simple → gpt-4o-mini
- 复杂任务 → complex → gpt-4o
- 解析失败 → 保守降级到 complex
- LLM 调用失败 → 同样保守降级

均通过 mock LLM 实现，无 OpenAI API 依赖。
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
from enterprise_agent.modules.m2_router import (
    COMPLEX_MODEL_KEY,
    SIMPLE_MODEL_KEY,
    make_router_node,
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
    return Config()


@pytest.fixture
def patch_llm(monkeypatch):
    def _patch(content: str = "", raise_exc=None):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            return _make_mock_llm(content, raise_exc=raise_exc)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


# ============================================================
# 简单 / 复杂分类
# ============================================================
class TestComplexityClassification:
    @pytest.mark.asyncio
    async def test_simple_task_routes_to_mini(self, cfg, patch_llm):
        patch_llm('{"complexity": "simple", "reasoning": "单一函数实现"}')
        node = make_router_node(cfg)
        out = await node(
            {"messages": [HumanMessage("写一个斐波那契函数")]},
            {},
        )
        assert out["complexity"] == "simple"
        assert out["selected_model"] == SIMPLE_MODEL_KEY

    @pytest.mark.asyncio
    async def test_complex_task_routes_to_full(self, cfg, patch_llm):
        patch_llm('{"complexity": "complex", "reasoning": "涉及架构重构"}')
        node = make_router_node(cfg)
        out = await node(
            {"messages": [HumanMessage("帮我重构整个微服务的认证模块")]},
            {},
        )
        assert out["complexity"] == "complex"
        assert out["selected_model"] == COMPLEX_MODEL_KEY


# ============================================================
# 解析容错
# ============================================================
class TestRouterParsing:
    @pytest.mark.asyncio
    async def test_markdown_fenced_json(self, cfg, patch_llm):
        patch_llm('```json\n{"complexity": "simple", "reasoning": "x"}\n```')
        node = make_router_node(cfg)
        out = await node({"messages": [HumanMessage("test")]}, {})
        assert out["complexity"] == "simple"

    @pytest.mark.asyncio
    async def test_extra_prose_around_json(self, cfg, patch_llm):
        patch_llm('Here is my answer:\n{"complexity": "complex"}\n--END--')
        node = make_router_node(cfg)
        out = await node({"messages": [HumanMessage("test")]}, {})
        assert out["complexity"] == "complex"


# ============================================================
# 保守降级
# ============================================================
class TestConservativeFallback:
    @pytest.mark.asyncio
    async def test_unparseable_output_falls_back_to_complex(self, cfg, patch_llm):
        patch_llm("总而言之，这个任务还是挺难的，要小心")  # 无 JSON
        node = make_router_node(cfg)
        out = await node({"messages": [HumanMessage("test")]}, {})
        # 没有 JSON、文本里没有 simple，保守选 complex
        assert out["complexity"] == "complex"
        assert out["selected_model"] == COMPLEX_MODEL_KEY

    @pytest.mark.asyncio
    async def test_invalid_value_falls_back_to_complex(self, cfg, patch_llm):
        patch_llm('{"complexity": "medium"}')  # 不在合法集合
        node = make_router_node(cfg)
        out = await node({"messages": [HumanMessage("test")]}, {})
        assert out["complexity"] == "complex"

    @pytest.mark.asyncio
    async def test_llm_exception_falls_back_to_complex(self, cfg, patch_llm):
        patch_llm(raise_exc=RuntimeError("API down"))
        node = make_router_node(cfg)
        out = await node({"messages": [HumanMessage("test")]}, {})
        assert out["complexity"] == "complex"
        assert out["selected_model"] == COMPLEX_MODEL_KEY
        assert "失败" in out["complexity_reasoning"] or "API" in out["complexity_reasoning"]


# ============================================================
# 边界
# ============================================================
class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_empty_messages_defaults_simple(self, cfg, patch_llm):
        patch_llm("")
        node = make_router_node(cfg)
        out = await node({"messages": []}, {})
        assert out["complexity"] == "simple"
        assert out["selected_model"] == SIMPLE_MODEL_KEY


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
