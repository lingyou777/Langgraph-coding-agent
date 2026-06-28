"""
================================================================
m4_reranker.py — Module 4: 深度 RAG 重排序
================================================================

职责：对 Tavily 返回的候选文档用本地 BGE Reranker 重新打分，
保留 Top-K 最相关结果喂给 LLM，剔除广告/低质内容。

设计要点：
1. 懒加载单例 BGE 模型（首次调用才下载/加载，后续复用）
2. 失败降级：模型加载失败 → 用 Tavily 原始 score 排序 → rerank_skipped=True
3. 工厂注入 cfg：top_k / device / model_name 都从 config 读
4. 全异步：CPU/GPU 推理用 asyncio.to_thread 包装

State 输入:
    raw_search_documents: list[dict]，每项含 {title, content, url, score}
    user_query / search_keywords: 重排时用作 query

State 输出:
    reranked_documents: list[dict]，多了 rerank_score 字段
    rerank_scores:      list[float]
    rerank_skipped:     True 表示走了降级路径
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, Optional

from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


# ============================================================
# 懒加载单例
# ============================================================
_RERANKER_HOLDER: dict = {"model": None, "loaded": False, "load_failed": False}


async def _get_reranker(cfg: Config):
    """
    异步获取 BGE Reranker 单例。
    首次调用：在线程里下载/加载模型（避免阻塞事件循环）。
    """
    if _RERANKER_HOLDER["loaded"]:
        return _RERANKER_HOLDER["model"]
    if _RERANKER_HOLDER["load_failed"]:
        return None

    def _sync_load():
        from FlagEmbedding import FlagReranker
        return FlagReranker(
            cfg.reranker_model,
            use_fp16=(cfg.reranker_device != "cpu"),
        )

    try:
        logger.info(f"[M4] 加载 BGE Reranker: {cfg.reranker_model} (device={cfg.reranker_device})")
        model = await asyncio.to_thread(_sync_load)
        _RERANKER_HOLDER["model"] = model
        _RERANKER_HOLDER["loaded"] = True
        logger.info("[M4] BGE Reranker 加载完成")
        return model
    except Exception as e:
        logger.warning(f"[M4] BGE 加载失败，将使用原始分数降级: {e}")
        _RERANKER_HOLDER["load_failed"] = True
        return None


# ============================================================
# 重排序节点工厂
# ============================================================
def make_reranker_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂函数：返回 reranker 节点。

    用法:
        builder.add_node("reranker", make_reranker_node(cfg))
    """

    async def reranker_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        docs = state.get("raw_search_documents", []) or []

        # 没有候选文档：直接 no-op
        if not docs:
            return {
                "current_step": "rerank_skipped_empty",
                "reranked_documents": [],
                "rerank_scores": [],
                "rerank_skipped": True,
            }

        # 候选文档少于 top_k：不需要重排，直接全部带过
        if len(docs) <= cfg.reranker_top_k:
            return {
                "current_step": "rerank_skipped_few",
                "reranked_documents": docs,
                "rerank_scores": [d.get("score", 0.0) for d in docs],
                "rerank_skipped": True,
            }

        # 构造 query
        query = _make_query(state)
        if not query:
            return {
                "current_step": "rerank_skipped_noquery",
                "reranked_documents": docs[: cfg.reranker_top_k],
                "rerank_scores": [d.get("score", 0.0) for d in docs[: cfg.reranker_top_k]],
                "rerank_skipped": True,
            }

        # 加载模型
        model = await _get_reranker(cfg)
        if model is None:
            # 降级：按 Tavily 原始 score 排序
            sorted_docs = sorted(docs, key=lambda d: d.get("score", 0.0), reverse=True)
            top_k = sorted_docs[: cfg.reranker_top_k]
            return {
                "current_step": "rerank_fallback_score",
                "reranked_documents": top_k,
                "rerank_scores": [d.get("score", 0.0) for d in top_k],
                "rerank_skipped": True,
            }

        # 真重排
        try:
            top_docs, scores = await _do_rerank(model, query, docs, cfg.reranker_top_k)
            logger.info(f"[M4] 重排完成: {len(docs)} → Top-{len(top_docs)}")
            return {
                "current_step": "reranked",
                "reranked_documents": top_docs,
                "rerank_scores": scores,
                "rerank_skipped": False,
            }
        except Exception as e:
            logger.warning(f"[M4] 推理失败，降级为原始分数: {e}")
            sorted_docs = sorted(docs, key=lambda d: d.get("score", 0.0), reverse=True)
            top_k = sorted_docs[: cfg.reranker_top_k]
            return {
                "current_step": "rerank_fallback_inference",
                "reranked_documents": top_k,
                "rerank_scores": [d.get("score", 0.0) for d in top_k],
                "rerank_skipped": True,
            }

    return reranker_node


# ============================================================
# 内部辅助
# ============================================================
def _make_query(state: EnterpriseState) -> str:
    """优先用 search_keywords 拼接，回退到 user_query。"""
    keywords = state.get("search_keywords", []) or []
    if keywords:
        return " ".join(keywords)
    return (state.get("user_query") or "").strip()


async def _do_rerank(model, query: str, docs: list[dict], top_k: int):
    """异步包装的真实推理。返回 (top_docs, scores)。"""
    pairs = [[query, _doc_to_text(d)] for d in docs]

    def _sync_compute():
        # FlagReranker.compute_score: 单对 → float, 多对 → list[float]
        return model.compute_score(pairs, normalize=True)

    raw_scores = await asyncio.to_thread(_sync_compute)
    if isinstance(raw_scores, (int, float)):
        raw_scores = [float(raw_scores)]
    scores = [float(s) for s in raw_scores]

    # 按分数降序取 Top-K
    indexed = list(zip(scores, docs))
    indexed.sort(key=lambda x: x[0], reverse=True)
    top = indexed[:top_k]

    top_docs = []
    top_scores = []
    for score, doc in top:
        new_doc = dict(doc)
        new_doc["rerank_score"] = score
        top_docs.append(new_doc)
        top_scores.append(score)
    return top_docs, top_scores


def _doc_to_text(doc: dict) -> str:
    """把文档拼成一段供 reranker 评分的文本。"""
    title = doc.get("title", "")
    content = doc.get("content", "")
    return f"{title}\n{content}".strip()


__all__ = ["make_reranker_node"]
