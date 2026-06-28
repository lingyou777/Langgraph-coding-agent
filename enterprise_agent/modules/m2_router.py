"""
================================================================
m2_router.py — Module 2: 智能路由（复杂度分类 + 模型选择）
================================================================

职责：在请求进入主流程前，由轻量分类器判断任务复杂度，
然后把对应的模型 key 写入 state.selected_model，
后续节点（synthesizer / code_executor）会自动用这个模型。

降本逻辑：
- 简单任务（"写个斐波那契"）→ gpt-4o-mini，成本约 1/15
- 复杂任务（"重构整个微服务"）→ gpt-4o，质量优先

分类器本身用 gpt-4o-mini，单次调用成本可忽略不计；
若大部分任务被分类为 simple，则全链路成本下降 40%+。

设计要点：
1. 工厂注入 cfg，可单测
2. 分类器使用 mini 模型（成本 ≈ 0）
3. 解析失败时保守降级 → 选 gpt-4o（错路径用强模型，避免质量崩盘）
4. 全异步
"""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


# ============================================================
# 分类器系统提示词
# ============================================================
ROUTER_SYSTEM_PROMPT = """你是任务复杂度分类器。给定一个用户请求，判定它是 "simple" 还是 "complex"。

## 分类标准

### simple（用 gpt-4o-mini 即可胜任）
- 单一函数 / 算法实现（"写个二分查找"、"实现冒泡排序"）
- 简单计算 / 数据处理（"算一下方差"、"反转字符串"）
- 单一信息查询（"查 FastAPI 最新版本"）
- 单一文件读写

### complex（需要 gpt-4o）
- **代码 / 概念深度讲解**：用户给出一段代码或概念名词，要求"解释 / 讲讲 / 分析 / 原理 / 为什么 / 怎么实现 / 什么意思"。这类问题对推理深度和准确性要求高，mini 容易写空泛废话
- **多文件 / 多模块改动**（"重构整个认证模块"）
- **系统设计 / 架构决策**（"设计一个分布式任务队列"）
- **性能优化 / 安全分析**（"分析这个查询为什么慢"）
- **多步推理 + 跨域综合**（"分析数据 + 对比方案 + 给出建议"）
- **复杂调试**（"诊断这个内存泄漏"）

## 输出格式（严格 JSON，不要 markdown 围栏）：

{
  "complexity": "simple",
  "reasoning": "用一句话说明为什么"
}

## 容错原则
- 不确定时倾向 "complex"（宁可贵一点，不要交付崩盘）
- 用户用了 "重构 / 设计 / 优化 / 分析整个 / 解释 / 讲讲 / 原理" 等词 → 倾向 complex
- 用户只想要"一个函数 / 一段代码 / 一个数值答案"且没有讲解需求 → 倾向 simple"""


# 默认模型 key 映射
SIMPLE_MODEL_KEY = "gpt-4o-mini"
COMPLEX_MODEL_KEY = "gpt-4o"


def make_router_node(
    cfg: Config,
    *,
    classifier_model_key: str = "gpt-4o-mini",
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂函数：返回路由器节点。

    Args:
        cfg: 全局配置
        classifier_model_key: 用于分类本身的模型（默认 mini，本身就是低成本）

    用法:
        builder.add_node("router", make_router_node(cfg))
    """

    async def router_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # 提取最新用户消息
        user_query = _extract_user_query(state)
        if not user_query:
            logger.warning("[M2.router] 无用户输入，默认 simple")
            return _route_result("simple", "无用户输入，使用默认模型")

        # 调用分类器
        try:
            verdict = await _classify(user_query, cfg, classifier_model_key)
            complexity = verdict.get("complexity", "complex")
            reason = verdict.get("reasoning", "")
        except Exception as e:
            logger.warning(f"[M2.router] 分类失败，保守选 complex: {e}")
            complexity = "complex"
            reason = f"分类器调用失败，保守选用强模型（{e}）"

        # 归一化（防 LLM 偶尔写错大小写或多余字符）
        complexity = complexity.strip().lower()
        if complexity not in {"simple", "complex"}:
            logger.warning(f"[M2.router] 未识别的 complexity={complexity}，保守降级")
            complexity = "complex"
            reason = f"分类输出 '{complexity}' 不在合法集合，保守降级"

        return _route_result(complexity, reason)

    return router_node


# ============================================================
# 内部辅助
# ============================================================
def _extract_user_query(state: EnterpriseState) -> str:
    """从 messages 拿最新用户消息；失败时回退 state.user_query。"""
    from langchain_core.messages import HumanMessage as HM
    for msg in reversed(state.get("messages", []) or []):
        if isinstance(msg, HM):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return state.get("user_query", "") or ""


async def _classify(
    user_query: str,
    cfg: Config,
    classifier_model_key: str,
) -> dict:
    """调用 LLM 做分类，返回 {complexity, reasoning}。"""
    import json
    import re

    llm = await cfg.aget_llm(classifier_model_key)
    response = await llm.ainvoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=user_query),
    ])
    raw = response.content if isinstance(response.content, str) else str(response.content)

    # 解析 JSON（容错三级）
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 剥 markdown 围栏
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # 抓第一个 { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # 兜底：从原文提取关键词
    lower = text.lower()
    if "simple" in lower and "complex" not in lower:
        return {"complexity": "simple", "reasoning": "从原文关键词推断（解析失败）"}
    return {"complexity": "complex", "reasoning": "JSON 解析失败，保守选 complex"}


def _route_result(complexity: str, reasoning: str) -> dict:
    """构造路由器节点的返回 dict。"""
    model_key = SIMPLE_MODEL_KEY if complexity == "simple" else COMPLEX_MODEL_KEY
    logger.info(f"[M2.router] complexity={complexity} → {model_key}")
    return {
        "current_step": "routed",
        "complexity": complexity,
        "complexity_reasoning": reasoning,
        "selected_model": model_key,
    }


__all__ = [
    "make_router_node",
    "SIMPLE_MODEL_KEY",
    "COMPLEX_MODEL_KEY",
]
