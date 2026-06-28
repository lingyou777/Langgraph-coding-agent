"""
================================================================
test_m6_summarizer.py
================================================================

M6 记忆压缩节点单测：
1. token 计数：消息长 → token 数高
2. check 节点：低于阈值 → summary_needed=False；高于 → True
3. compress 节点：跳过条件
4. compress 节点：mock LLM 生成摘要 + 发出 RemoveMessage
5. compress 节点：LLM 失败时不删除消息，记录错误
6. 路由函数

均通过 mock LLM 实现，无 OpenAI 依赖。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
)

from enterprise_agent.config import Config
from enterprise_agent.modules.m6_summarizer import (
    _count_tokens_for_messages,
    _messages_to_text,
    make_summarize_check_node,
    make_summarize_compress_node,
    route_after_summarize_check,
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
    cfg.summarizer_token_threshold = 100
    cfg.summarizer_keep_recent = 2
    return cfg


@pytest.fixture
def patch_llm(monkeypatch):
    def _patch(content: str = "前情提要：用户问了 X", raise_exc=None):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            return _make_mock_llm(content, raise_exc=raise_exc)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


def _msg_with_id(cls, content: str, msg_id: str):
    """创建带 id 的消息（RemoveMessage 需要 id 才能删除）。"""
    m = cls(content=content)
    m.id = msg_id
    return m


# ============================================================
# 内部辅助函数
# ============================================================
class TestTokenCounting:
    def test_empty_list(self):
        assert _count_tokens_for_messages([]) == 0

    def test_short_message_low_count(self):
        msgs = [HumanMessage(content="hi")]
        # "hi" + 4 开销 ≈ 5
        assert _count_tokens_for_messages(msgs) < 20

    def test_longer_message_higher_count(self):
        short = [HumanMessage(content="x")]
        long = [HumanMessage(content="hello world " * 50)]
        assert _count_tokens_for_messages(long) > _count_tokens_for_messages(short)


class TestMessagesToText:
    def test_human_and_ai_rendered(self):
        msgs = [HumanMessage(content="问"), AIMessage(content="答")]
        text = _messages_to_text(msgs)
        assert "User: 问" in text
        assert "AI: 答" in text


# ============================================================
# check 节点
# ============================================================
class TestSummarizeCheck:
    @pytest.mark.asyncio
    async def test_below_threshold_no_summary(self, cfg):
        node = make_summarize_check_node(cfg)
        out = await node(
            {"messages": [HumanMessage("短消息")]},
            {},
        )
        assert out["summary_needed"] is False
        assert out["token_count"] < cfg.summarizer_token_threshold

    @pytest.mark.asyncio
    async def test_above_threshold_triggers(self, cfg):
        cfg.summarizer_token_threshold = 10  # 极低阈值方便测试
        node = make_summarize_check_node(cfg)
        msgs = [HumanMessage(content="x" * 200) for _ in range(3)]
        out = await node({"messages": msgs}, {})
        assert out["summary_needed"] is True
        assert out["token_count"] > 10

    @pytest.mark.asyncio
    async def test_empty_messages_no_summary(self, cfg):
        node = make_summarize_check_node(cfg)
        out = await node({"messages": []}, {})
        assert out["summary_needed"] is False
        assert out["token_count"] == 0


# ============================================================
# compress 节点
# ============================================================
class TestSummarizeCompress:
    @pytest.mark.asyncio
    async def test_skipped_when_summary_not_needed(self, cfg, patch_llm):
        patch_llm()
        node = make_summarize_compress_node(cfg)
        out = await node({"summary_needed": False, "messages": []}, {})
        assert out["current_step"] == "summarize_skipped"

    @pytest.mark.asyncio
    async def test_skipped_when_too_few_messages(self, cfg, patch_llm):
        """消息数 ≤ keep_recent → 没有可压缩的旧消息。"""
        patch_llm()
        cfg.summarizer_keep_recent = 5
        node = make_summarize_compress_node(cfg)
        msgs = [HumanMessage("a"), AIMessage("b")]
        out = await node({"summary_needed": True, "messages": msgs}, {})
        assert out["current_step"] == "summarize_skipped"

    @pytest.mark.asyncio
    async def test_normal_compression_emits_remove_messages(self, cfg, patch_llm):
        """正常路径：旧消息有 id → 应产生 RemoveMessage 列表 + 新摘要。"""
        patch_llm("📝 用户问 A，AI 答 B；用户又问 C，AI 答 D。")
        cfg.summarizer_keep_recent = 2
        node = make_summarize_compress_node(cfg)

        # 6 条消息：前 4 条应被压缩，后 2 条保留
        msgs = [
            _msg_with_id(HumanMessage, "Q1", "h1"),
            _msg_with_id(AIMessage, "A1", "a1"),
            _msg_with_id(HumanMessage, "Q2", "h2"),
            _msg_with_id(AIMessage, "A2", "a2"),
            _msg_with_id(HumanMessage, "Q3", "h3"),  # 保留
            _msg_with_id(AIMessage, "A3", "a3"),     # 保留
        ]
        out = await node(
            {"summary_needed": True, "messages": msgs, "summary_history": ""},
            {},
        )

        # 应有 4 个 RemoveMessage
        removes = out["messages"]
        assert len(removes) == 4
        assert all(isinstance(m, RemoveMessage) for m in removes)
        removed_ids = {m.id for m in removes}
        assert removed_ids == {"h1", "a1", "h2", "a2"}

        # 摘要被写入
        assert "用户" in out["summary_history"] or "📝" in out["summary_history"]
        assert out["summary_needed"] is False

    @pytest.mark.asyncio
    async def test_skips_messages_without_id(self, cfg, patch_llm):
        """没有 id 的消息无法被 RemoveMessage 删除，应被跳过。"""
        patch_llm("摘要")
        cfg.summarizer_keep_recent = 1
        node = make_summarize_compress_node(cfg)

        msgs = [
            HumanMessage("无id"),  # 没 id
            _msg_with_id(AIMessage, "有id", "x1"),
            _msg_with_id(HumanMessage, "保留", "x2"),
        ]
        out = await node(
            {"summary_needed": True, "messages": msgs, "summary_history": ""},
            {},
        )
        # 只删 1 条（"x1"），无 id 的那条被跳过
        removes = out["messages"]
        assert len(removes) == 1
        assert removes[0].id == "x1"

    @pytest.mark.asyncio
    async def test_llm_failure_records_error(self, cfg, patch_llm):
        patch_llm(raise_exc=RuntimeError("API down"))
        cfg.summarizer_keep_recent = 1
        node = make_summarize_compress_node(cfg)
        msgs = [
            _msg_with_id(HumanMessage, "old", "h1"),
            _msg_with_id(AIMessage, "old_resp", "a1"),
            _msg_with_id(HumanMessage, "keep", "h2"),
        ]
        out = await node(
            {"summary_needed": True, "messages": msgs, "summary_history": ""},
            {},
        )
        # 失败时应记错误，不应有 RemoveMessage
        assert out["current_step"] == "summarize_failed"
        assert out["last_error_type"] == "summarizer"
        assert "messages" not in out  # 没动消息


# ============================================================
# 路由
# ============================================================
class TestRouting:
    def test_routes_to_compress_when_needed(self):
        assert route_after_summarize_check({"summary_needed": True}) == "compress"

    def test_routes_to_skip_otherwise(self):
        assert route_after_summarize_check({"summary_needed": False}) == "skip"
        assert route_after_summarize_check({}) == "skip"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
