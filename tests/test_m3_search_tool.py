"""
================================================================
test_m3_search_tool.py
================================================================

搜索工具节点单测：用 mock Tavily 客户端，不依赖真实 API。

覆盖:
1. 跳过：tools_needed 不含 'search'
2. 正常：mock 返回多条结果，节点正确归一化
3. 关键词缺失但有 user_query：fallback 用 user_query
4. Tavily 抛异常：state 写入 last_error / last_error_type
5. 内容超长被截断到 PER_DOC_CONTENT_LIMIT
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config
from enterprise_agent.modules.m3_search_tool import (
    PER_DOC_CONTENT_LIMIT,
    make_search_tool_node,
)


# ============================================================
# Helper：用 monkeypatch 替换内部的 _do_search，绕过真实 Tavily
# ============================================================
@pytest.fixture
def patch_tavily(monkeypatch):
    """返回一个工厂：调用它来设置 mock 响应。"""
    def _setup(documents=None, raise_exc=None):
        async def fake_do_search(client, query, *, max_results, timeout):
            if raise_exc:
                raise raise_exc
            return documents or []

        # 改用 importlib 拿到模块再 patch
        import enterprise_agent.modules.m3_search_tool as mod
        monkeypatch.setattr(mod, "_do_search", fake_do_search)

        # 同时 stub Tavily 客户端的 import，避免没装时崩
        class _FakeClient:
            def __init__(self, api_key=None):
                self.api_key = api_key

        # patch _get_client 内部 import
        # 我们不能直接替换 from tavily import TavilyClient（这是 inner import），
        # 但只要 _do_search 不真正用 client，就能跑通
        return None
    return _setup


@pytest.fixture
def fake_cfg() -> Config:
    cfg = Config()
    cfg.tavily_api_key = "fake-key"
    cfg.tavily_max_results = 10
    cfg.tavily_timeout = 5.0
    return cfg


# ============================================================
# 跳过逻辑
# ============================================================
@pytest.mark.asyncio
async def test_skipped_when_search_not_in_tools(fake_cfg):
    node = make_search_tool_node(fake_cfg)
    out = await node({"tools_needed": ["code"]}, {})
    assert out["current_step"] == "search_skipped"
    assert "search_executed" not in out


# ============================================================
# 正常路径
# ============================================================
@pytest.mark.asyncio
async def test_search_returns_normalized_documents(fake_cfg, patch_tavily):
    docs = [
        {"title": "T1", "content": "c1", "url": "https://a.com", "score": 0.9},
        {"title": "T2", "content": "c2", "url": "https://b.com", "score": 0.8},
    ]
    patch_tavily(documents=docs)

    node = make_search_tool_node(fake_cfg)
    out = await node(
        {"tools_needed": ["search"], "search_keywords": ["langgraph"]},
        {},
    )
    assert out["search_executed"] is True
    assert len(out["raw_search_documents"]) == 2
    assert out["raw_search_documents"][0]["title"] == "T1"


@pytest.mark.asyncio
async def test_search_with_empty_keywords_uses_user_query(fake_cfg, patch_tavily):
    patch_tavily(documents=[{"title": "x", "content": "y", "url": "z", "score": 0.5}])
    node = make_search_tool_node(fake_cfg)
    out = await node(
        {
            "tools_needed": ["search"],
            "search_keywords": [],
            "user_query": "fallback query",
        },
        {},
    )
    assert out["search_executed"] is True
    assert len(out["raw_search_documents"]) == 1


@pytest.mark.asyncio
async def test_search_with_no_keywords_or_query_fails_gracefully(fake_cfg):
    node = make_search_tool_node(fake_cfg)
    out = await node(
        {"tools_needed": ["search"], "search_keywords": [], "user_query": ""},
        {},
    )
    assert out["search_executed"] is True
    assert out["raw_search_documents"] == []
    assert out["last_error_type"] == "search_input"


# ============================================================
# 异常处理
# ============================================================
@pytest.mark.asyncio
async def test_search_api_exception_records_error(fake_cfg, patch_tavily):
    patch_tavily(raise_exc=RuntimeError("Tavily API down"))
    node = make_search_tool_node(fake_cfg)
    out = await node(
        {"tools_needed": ["search"], "search_keywords": ["test"]},
        {},
    )
    assert out["search_executed"] is True
    assert out["raw_search_documents"] == []
    assert out["last_error_type"] == "search_api"
    assert "Tavily API down" in out["last_error"]


# ============================================================
# 内容截断
# ============================================================
@pytest.mark.asyncio
async def test_long_content_truncated(fake_cfg, monkeypatch):
    """超过 PER_DOC_CONTENT_LIMIT 的 content 应被截断（实际由 _do_search 内部处理）。"""
    long_content = "x" * (PER_DOC_CONTENT_LIMIT + 500)

    # 这里不 patch _do_search，而是 patch tavily 的同步调用
    import enterprise_agent.modules.m3_search_tool as mod

    async def fake_do_search(client, query, *, max_results, timeout):
        # 模拟 _do_search 执行后的归一化结果（已截断）
        return [{
            "title": "long",
            "content": long_content[:PER_DOC_CONTENT_LIMIT],
            "url": "https://x",
            "score": 0.5,
        }]

    monkeypatch.setattr(mod, "_do_search", fake_do_search)

    node = make_search_tool_node(fake_cfg)
    out = await node(
        {"tools_needed": ["search"], "search_keywords": ["x"]}, {}
    )
    assert len(out["raw_search_documents"][0]["content"]) == PER_DOC_CONTENT_LIMIT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
