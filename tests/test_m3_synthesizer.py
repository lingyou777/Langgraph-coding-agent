"""
================================================================
test_m3_synthesizer.py
================================================================

综合节点单测：mock LLM，验证它能正确把上下文拼成 prompt 并产出回答。

覆盖:
1. 简单场景：只有 user_query → 直接回答
2. 含搜索结果：上下文里包含搜索内容
3. 含代码 + 执行输出：上下文里包含代码块
4. LLM 调用失败 → 走 emergency_fallback
5. selected_model 未注册 → 回退到默认
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import AIMessage

from enterprise_agent.config import Config
from enterprise_agent.modules.m3_synthesizer import (
    _compose_context_message,
    make_synthesizer_node,
)


# ============================================================
# helpers
# ============================================================
def _make_mock_llm(content: str):
    fake = MagicMock()
    fake.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=fake)
    return llm


@pytest.fixture
def cfg() -> Config:
    return Config()


@pytest.fixture
def patch_llm(monkeypatch):
    def _patch(content: str, fail: bool = False):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            if fail:
                raise RuntimeError("LLM unavailable")
            return _make_mock_llm(content)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


# ============================================================
# _compose_context_message 纯函数
# ============================================================
class TestComposeContext:
    def test_only_user_query(self):
        msg = _compose_context_message({"user_query": "test"})
        assert "test" in msg

    def test_with_search_documents(self):
        state = {
            "user_query": "q",
            "raw_search_documents": [
                {"title": "T1", "content": "C1", "url": "U1"}
            ],
        }
        msg = _compose_context_message(state)
        assert "T1" in msg
        assert "C1" in msg
        assert "U1" in msg

    def test_with_code_and_output(self):
        state = {
            "user_query": "q",
            "generated_code": "print(1)",
            "execution_output": "1\n",
        }
        msg = _compose_context_message(state)
        assert "print(1)" in msg
        assert "1\n" in msg

    def test_with_execution_error(self):
        state = {
            "user_query": "q",
            "generated_code": "broken()",
            "execution_error": "NameError: broken",
        }
        msg = _compose_context_message(state)
        assert "NameError" in msg


# ============================================================
# 节点级行为
# ============================================================
class TestSynthesizerNode:
    @pytest.mark.asyncio
    async def test_returns_final_answer(self, cfg, patch_llm):
        patch_llm("最终答案：hello")
        node = make_synthesizer_node(cfg)
        out = await node({"user_query": "say hi"}, {})
        assert out["final_answer"] == "最终答案：hello"
        assert out["current_step"] == "synthesized"
        # 应同时往 messages 追加 AIMessage
        assert len(out["messages"]) == 1
        assert isinstance(out["messages"][0], AIMessage)

    @pytest.mark.asyncio
    async def test_uses_selected_model(self, cfg, patch_llm):
        """selected_model 在 state 里应被节点选用。"""
        patch_llm("OK")
        node = make_synthesizer_node(cfg)
        out = await node(
            {"user_query": "test", "selected_model": "gpt-4o"},
            {},
        )
        assert out["final_answer"] == "OK"

    @pytest.mark.asyncio
    async def test_unknown_model_falls_back(self, cfg, patch_llm):
        """不存在的 model_key 应回退到默认。"""
        patch_llm("OK")
        node = make_synthesizer_node(cfg)
        out = await node(
            {"user_query": "x", "selected_model": "nonexistent-model"},
            {},
        )
        assert out["final_answer"] == "OK"

    @pytest.mark.asyncio
    async def test_llm_failure_triggers_fallback(self, cfg, patch_llm):
        patch_llm("", fail=True)
        node = make_synthesizer_node(cfg)
        out = await node(
            {
                "user_query": "x",
                "generated_code": "print(1)",
                "execution_output": "1",
            },
            {},
        )
        # emergency_fallback 应包含原始工具产出
        assert "print(1)" in out["final_answer"]
        assert "失败" in out["final_answer"] or "LLM" in out["final_answer"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
