"""
================================================================
test_m4_reranker.py
================================================================

M4 重排序节点单测：mock BGE 模型，覆盖：
1. 空文档列表 → 直接跳过
2. 文档少于 top_k → 跳过重排但保留全部
3. BGE 加载失败 → 降级到原始 score 排序
4. 推理失败 → 同上降级
5. 正常路径：mock 返回不同分数 → 正确按降序选 Top-K
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config
import enterprise_agent.modules.m4_reranker as m4
from enterprise_agent.modules.m4_reranker import make_reranker_node


@pytest.fixture
def cfg() -> Config:
    cfg = Config()
    cfg.reranker_top_k = 3
    return cfg


@pytest.fixture(autouse=True)
def reset_holder():
    """每个测试前后清空全局单例，防止互相污染。"""
    m4._RERANKER_HOLDER["model"] = None
    m4._RERANKER_HOLDER["loaded"] = False
    m4._RERANKER_HOLDER["load_failed"] = False
    yield
    m4._RERANKER_HOLDER["model"] = None
    m4._RERANKER_HOLDER["loaded"] = False
    m4._RERANKER_HOLDER["load_failed"] = False


# ============================================================
# 空 / 少量文档场景
# ============================================================
class TestSkipBranches:
    @pytest.mark.asyncio
    async def test_empty_docs_skipped(self, cfg):
        node = make_reranker_node(cfg)
        out = await node(
            {"raw_search_documents": [], "user_query": "x"},
            {},
        )
        assert out["rerank_skipped"] is True
        assert out["reranked_documents"] == []

    @pytest.mark.asyncio
    async def test_few_docs_passthrough(self, cfg):
        """文档数 ≤ top_k → 不重排，全部保留。"""
        cfg.reranker_top_k = 5
        node = make_reranker_node(cfg)
        docs = [{"title": f"T{i}", "content": "x", "url": "u", "score": 0.5} for i in range(3)]
        out = await node(
            {"raw_search_documents": docs, "user_query": "test"},
            {},
        )
        assert out["rerank_skipped"] is True
        assert len(out["reranked_documents"]) == 3


# ============================================================
# 加载失败 / 推理失败的降级
# ============================================================
class TestFallbackPaths:
    @pytest.mark.asyncio
    async def test_model_load_failure_falls_back_to_score(self, cfg, monkeypatch):
        """模拟 BGE 加载失败：应按原始 score 降序取 Top-K。"""
        async def fake_get_reranker(c):
            m4._RERANKER_HOLDER["load_failed"] = True
            return None
        monkeypatch.setattr(m4, "_get_reranker", fake_get_reranker)

        cfg.reranker_top_k = 2
        docs = [
            {"title": "low", "content": "x", "url": "u1", "score": 0.1},
            {"title": "high", "content": "x", "url": "u2", "score": 0.9},
            {"title": "mid", "content": "x", "url": "u3", "score": 0.5},
        ]
        node = make_reranker_node(cfg)
        out = await node(
            {"raw_search_documents": docs, "user_query": "q"},
            {},
        )
        assert out["rerank_skipped"] is True
        assert len(out["reranked_documents"]) == 2
        # 按 score 降序：high → mid
        assert out["reranked_documents"][0]["title"] == "high"
        assert out["reranked_documents"][1]["title"] == "mid"

    @pytest.mark.asyncio
    async def test_inference_exception_falls_back(self, cfg, monkeypatch):
        """BGE 加载成功但推理时抛异常 → 降级到 score 排序。"""
        fake_model = MagicMock()
        fake_model.compute_score = MagicMock(side_effect=RuntimeError("CUDA OOM"))

        async def fake_get_reranker(c):
            return fake_model
        monkeypatch.setattr(m4, "_get_reranker", fake_get_reranker)

        cfg.reranker_top_k = 1
        docs = [
            {"title": "a", "content": "x", "url": "u", "score": 0.3},
            {"title": "b", "content": "x", "url": "u", "score": 0.8},
        ]
        node = make_reranker_node(cfg)
        out = await node(
            {"raw_search_documents": docs, "user_query": "q"},
            {},
        )
        assert out["rerank_skipped"] is True
        assert out["reranked_documents"][0]["title"] == "b"


# ============================================================
# 正常重排
# ============================================================
class TestNormalReranking:
    @pytest.mark.asyncio
    async def test_reorders_by_bge_score(self, cfg, monkeypatch):
        """BGE 给出的分数和原始 score 不同 → 重排结果应跟 BGE 走。"""
        # 原始分数：a 高 b 低；BGE 分数反过来
        bge_scores = [0.1, 0.9, 0.4]  # 对应 docs 顺序
        fake_model = MagicMock()
        fake_model.compute_score = MagicMock(return_value=bge_scores)

        async def fake_get_reranker(c):
            return fake_model
        monkeypatch.setattr(m4, "_get_reranker", fake_get_reranker)

        cfg.reranker_top_k = 2
        docs = [
            {"title": "originally_high", "content": "x", "url": "u1", "score": 0.9},
            {"title": "winner_after_rerank", "content": "x", "url": "u2", "score": 0.2},
            {"title": "middle", "content": "x", "url": "u3", "score": 0.5},
        ]
        node = make_reranker_node(cfg)
        out = await node(
            {"raw_search_documents": docs, "user_query": "test"},
            {},
        )
        assert out["rerank_skipped"] is False
        assert len(out["reranked_documents"]) == 2
        # BGE 给 winner_after_rerank 0.9，应排第一
        assert out["reranked_documents"][0]["title"] == "winner_after_rerank"
        # 每条文档应被注入 rerank_score
        assert "rerank_score" in out["reranked_documents"][0]

    @pytest.mark.asyncio
    async def test_query_uses_keywords_first(self, cfg, monkeypatch):
        captured_pairs: dict = {}

        def capture(pairs, normalize=True):
            captured_pairs["data"] = pairs
            return [0.5] * len(pairs)

        fake_model = MagicMock()
        fake_model.compute_score = capture

        async def fake_get_reranker(c):
            return fake_model
        monkeypatch.setattr(m4, "_get_reranker", fake_get_reranker)

        cfg.reranker_top_k = 2
        docs = [{"title": f"T{i}", "content": "x", "url": "u", "score": 0.5} for i in range(4)]
        node = make_reranker_node(cfg)
        await node(
            {
                "raw_search_documents": docs,
                "search_keywords": ["FastAPI", "中间件"],
                "user_query": "(应被关键词覆盖)",
            },
            {},
        )
        # query 应是 "FastAPI 中间件"
        first_pair = captured_pairs["data"][0]
        assert first_pair[0] == "FastAPI 中间件"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
