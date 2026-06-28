"""
================================================================
m3_search_tool.py — Module 3.C: Tavily 搜索工具节点
================================================================

职责：根据 planner 给出的关键词，调用 Tavily API 拉取最多 N 条搜索结果。
- 异步调用（asyncio.to_thread 包装 tavily-python，因为它没有原生 async 客户端）
- 失败兜底：抛异常时设置 last_error 供 M7 自愈使用
- 输出 raw_search_documents 给后续 M4 重排消费

State 输入:
    search_keywords: planner 提取的关键词
    user_query:       用户原始问题（fallback 用）

State 输出:
    raw_search_documents: list[dict]，每项含 {title, content, url, score}
    search_executed:      True
    last_error / last_error_type: 失败时填充

设计要点：
1. 工厂注入 cfg：测试时可换 mock_tavily
2. 跳过逻辑：tools_needed 不含 "search" → 直接 no-op
3. 截断 content 到 1500 字符（避免单条文档喂爆 LLM）
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional

from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)

# 每条文档 content 的最大字符数（喂给 LLM 前的预截断）
PER_DOC_CONTENT_LIMIT = 1500


def make_search_tool_node(
    cfg: Config,
) -> Callable[[EnterpriseState, dict], Awaitable[dict]]:
    """
    工厂函数：返回 search_tool 节点。

    用法:
        builder.add_node("search_tool", make_search_tool_node(cfg))
    """
    # 懒加载客户端（首次调用时才创建，节点函数被多次调用时复用）
    _client_holder: dict[str, Any] = {"client": None}

    async def _get_client():
        """异步获取 Tavily 客户端（线程安全的懒加载）。"""
        if _client_holder["client"] is None:
            from tavily import TavilyClient
            _client_holder["client"] = TavilyClient(api_key=cfg.tavily_api_key)
        return _client_holder["client"]

    async def search_tool_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # ---- 跳过 ----
        if "search" not in state.get("tools_needed", []):
            logger.debug("[M3.search] tools_needed 不含 'search'，跳过")
            return {"current_step": "search_skipped"}

        # ---- 选择查询关键词 ----
        keywords = state.get("search_keywords", []) or []
        if not keywords:
            # 退而求其次，用 user_query 兜底
            fallback = state.get("user_query", "").strip()
            if not fallback:
                logger.warning("[M3.search] 既没有 search_keywords 也没有 user_query，跳过")
                return {
                    "current_step": "search_failed",
                    "search_executed": True,
                    "raw_search_documents": [],
                    "last_error": "缺少搜索关键词",
                    "last_error_type": "search_input",
                }
            keywords = [fallback]

        # 多关键词时为每个关键词独立调一次 Tavily（最多 4 路并行）
        # 这样每个查询能拿到精准的 answer 摘要，避免多主题混合时摘要偏向其中一个
        queries: list[str] = []
        for k in keywords[:4]:
            q = k.strip() if isinstance(k, str) else str(k).strip()
            if q:
                queries.append(q)
        if not queries:
            queries = [state.get("user_query", "").strip() or " ".join(keywords)]

        logger.info(f"[M3.search] 拆分为 {len(queries)} 个查询: {queries}")

        try:
            # 并行调用：每个 query 独立一次 Tavily
            client = await _get_client()
            tasks = [
                _do_search(
                    client, q,
                    max_results=cfg.tavily_max_results,
                    timeout=cfg.tavily_timeout,
                )
                for q in queries
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            merged_docs: list[dict] = []
            answer_parts: list[str] = []
            seen_urls: set[str] = set()
            for q, res in zip(queries, results):
                if isinstance(res, Exception):
                    logger.warning(f"[M3.search] 子查询失败 {q!r}: {res}")
                    continue
                docs, ans = res
                # URL 去重
                for d in docs:
                    url = d.get("url", "")
                    if url and url in seen_urls:
                        continue
                    if url:
                        seen_urls.add(url)
                    merged_docs.append(d)
                # 拼接 answer，每条标注它的查询
                if ans:
                    answer_parts.append(f"【针对：{q}】\n{ans}")

            search_answer = "\n\n".join(answer_parts)
            logger.info(
                f"[M3.search] 合并 {len(merged_docs)} 条结果，"
                f"answer 段数={len(answer_parts)}"
            )
            return {
                "current_step": "search_done",
                "search_executed": True,
                "raw_search_documents": merged_docs,
                "search_answer": search_answer,
            }
        except Exception as e:
            msg = f"Tavily 搜索失败: {e}"
            logger.error(f"[M3.search] {msg}")
            return {
                "current_step": "search_failed",
                "search_executed": True,
                "raw_search_documents": [],
                "last_error": msg,
                "last_error_type": "search_api",
            }

    return search_tool_node


# ============================================================
# 内部辅助：实际的搜索调用（异步包装）
# ============================================================
async def _do_search(
    client: Any,
    query: str,
    *,
    max_results: int,
    timeout: float,
) -> tuple[list[dict], str]:
    """
    异步执行 Tavily 搜索。
    - tavily-python 客户端是同步的，用 asyncio.to_thread 转异步
    - 加 timeout 超时保护
    - 返回 (文档列表, Tavily 自带的 answer 摘要)
    """
    def _sync_call() -> dict:
        return client.search(
            query=query,
            search_depth="basic",
            include_answer=True,
            include_raw_content=False,
            max_results=max_results,
        )

    raw = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=timeout)

    # 标准化输出格式
    documents: list[dict] = []
    for item in raw.get("results", []) or []:
        content = (item.get("content") or "")[:PER_DOC_CONTENT_LIMIT]
        documents.append({
            "title": item.get("title", ""),
            "content": content,
            "url": item.get("url", ""),
            "score": float(item.get("score", 0.0) or 0.0),
        })
    answer = (raw.get("answer") or "").strip()
    return documents, answer


__all__ = ["make_search_tool_node"]
