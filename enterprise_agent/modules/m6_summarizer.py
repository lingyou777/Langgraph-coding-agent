"""
================================================================
m6_summarizer.py — Module 6: 记忆压缩与滚动上下文
================================================================

职责：当对话历史 token 数突破阈值时，把最早的若干消息用 LLM 压缩成"前情提要"，
然后从 messages 列表里删掉这些旧消息，只保留摘要 + 最近 N 条消息。

工作流：
1. summarize_check 节点：用 tiktoken 计 messages 总 token 数，超阈值则 summary_needed=True
2. summarize_compress 节点：调用 LLM 生成新摘要，并发出 RemoveMessage 删除旧消息

State 关键字段:
    messages:         add_messages reducer（支持 RemoveMessage 删除）
    summary_history:  累积摘要（跨轮持久化）
    token_count:      当前估算 token 数
    summary_needed:   触发标志

设计要点：
1. tiktoken 估 token 数（使用 cl100k_base，gpt-4 系列通用）
2. RemoveMessage：LangGraph 删除消息的官方方式
3. 工厂注入 cfg：阈值、保留条数都从 config 读
4. 全异步：LLM 调用 + token 计数（计数本身是 CPU，但被 to_thread 包装）
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


# 节点名常量
NODE_SUMMARIZE_CHECK = "summarize_check"
NODE_SUMMARIZE_COMPRESS = "summarize_compress"


SUMMARIZER_SYSTEM_PROMPT = """你是对话历史压缩器。

输入：一段编程助手与用户的对话历史（人话 + AI 回答）。
任务：把它压缩成一段简洁的"前情提要"，保留：
- 用户问过的核心问题
- AI 给出的关键代码 / 结论 / 文件
- 任何会影响后续对话的上下文（如用户的偏好、未完成的任务）

要求：
- 用第三人称叙述（"用户问了 X，AI 回答了 Y"）
- 控制在 200 字以内
- 不要重复细节，提炼即可
- 不要加任何 markdown 围栏，直接输出纯文本"""


# ============================================================
# 1. 检查节点：计 token 数，决定是否触发压缩
# ============================================================
def make_summarize_check_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """工厂：返回 summarize_check 节点（只读，决定是否需要压缩）。"""

    async def summarize_check_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        messages = state.get("messages", []) or []
        if not messages:
            return {"token_count": 0, "summary_needed": False}

        # 异步计 token（避免阻塞）
        total_tokens = await asyncio.to_thread(_count_tokens_for_messages, messages)
        threshold = cfg.summarizer_token_threshold
        needed = total_tokens > threshold

        if needed:
            logger.info(
                f"[M6] token_count={total_tokens} > 阈值 {threshold}，触发压缩"
            )
        return {
            "current_step": "summarize_checked",
            "token_count": total_tokens,
            "summary_needed": needed,
        }

    return summarize_check_node


# ============================================================
# 2. 压缩节点：LLM 摘要旧消息 + RemoveMessage 删除
# ============================================================
def make_summarize_compress_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂：返回 summarize_compress 节点。

    行为：
    1. 取出 messages，分成 [old, recent] 两段（recent 是最后 keep_recent 条）
    2. 把 old 喂给 LLM 生成新摘要
    3. 把新摘要拼到 summary_history 后
    4. 通过 RemoveMessage 删除 old 中所有消息
    """

    async def summarize_compress_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        if not state.get("summary_needed", False):
            return {"current_step": "summarize_skipped"}

        messages = state.get("messages", []) or []
        keep_recent = cfg.summarizer_keep_recent

        if len(messages) <= keep_recent:
            logger.debug(f"[M6] 消息数 {len(messages)} ≤ keep_recent {keep_recent}，无需压缩")
            return {"current_step": "summarize_skipped", "summary_needed": False}

        old_msgs = messages[:-keep_recent]
        # 没有 id 的消息无法被 RemoveMessage 删除，跳过这部分
        removable = [m for m in old_msgs if getattr(m, "id", None)]

        # 构造给 LLM 的对话文本
        old_text = _messages_to_text(old_msgs)
        prev_summary = state.get("summary_history", "")

        # 调用 LLM
        try:
            llm = await cfg.aget_llm("gpt-4o-mini")  # 摘要任务用 mini 即可
            user_msg = (
                f"已有的前情提要（如有）:\n{prev_summary or '（无）'}\n\n"
                f"以下是新增需要压缩的对话历史:\n\n{old_text}\n\n"
                f"请结合两部分输出更新后的前情提要。"
            )
            response = await llm.ainvoke([
                SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            new_summary = (
                response.content if isinstance(response.content, str)
                else str(response.content)
            ).strip()
        except Exception as e:
            logger.warning(f"[M6] 摘要生成失败: {e}（保留旧摘要，跳过删除）")
            return {
                "current_step": "summarize_failed",
                "summary_needed": False,
                "last_error": f"摘要生成失败: {e}",
                "last_error_type": "summarizer",
            }

        # 用 RemoveMessage 删除旧消息
        remove_actions = [RemoveMessage(id=m.id) for m in removable]
        logger.info(
            f"[M6] 压缩完成：删除 {len(remove_actions)} 条旧消息，"
            f"保留 {keep_recent} 条最新，摘要长度 {len(new_summary)}"
        )

        return {
            "current_step": "summarized",
            "messages": remove_actions,
            "summary_history": new_summary,
            "summary_needed": False,
        }

    return summarize_compress_node


# ============================================================
# 路由：check 节点之后是否进 compress
# ============================================================
def route_after_summarize_check(state: EnterpriseState) -> str:
    """summary_needed=True → 进 compress；否则跳过。"""
    return "compress" if state.get("summary_needed", False) else "skip"


# ============================================================
# 内部辅助
# ============================================================
def _get_encoder():
    """懒加载 tiktoken 编码器（cl100k_base 适配 gpt-4 系列）。"""
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def _count_tokens_for_messages(messages: list[BaseMessage]) -> int:
    """估算消息列表的总 token 数。"""
    try:
        enc = _get_encoder()
        total = 0
        for m in messages:
            content = m.content if isinstance(m.content, str) else str(m.content)
            total += len(enc.encode(content))
            # 每条消息有约 4 个角色/分隔 token 开销（OpenAI 经验值）
            total += 4
        return total
    except Exception as e:
        logger.warning(f"[M6] tiktoken 计数失败，回退字符数估算: {e}")
        # 字符数 / 2 是中英混合的粗略估计
        return sum(
            len(m.content if isinstance(m.content, str) else str(m.content)) // 2
            for m in messages
        )


def _messages_to_text(messages: list[BaseMessage]) -> str:
    """把消息列表渲染成"User: ... / AI: ..."格式的对话文本。"""
    lines = []
    for m in messages:
        role = (
            "User" if isinstance(m, HumanMessage)
            else "AI" if isinstance(m, AIMessage)
            else "System" if isinstance(m, SystemMessage)
            else "Other"
        )
        content = m.content if isinstance(m.content, str) else str(m.content)
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


__all__ = [
    "NODE_SUMMARIZE_CHECK",
    "NODE_SUMMARIZE_COMPRESS",
    "make_summarize_check_node",
    "make_summarize_compress_node",
    "route_after_summarize_check",
]
