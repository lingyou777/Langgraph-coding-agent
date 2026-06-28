"""
================================================================
m3_synthesizer.py — Module 3.F: 答案综合节点
================================================================

职责：把 search/code/file 等工具节点产生的所有上下文综合成一份完整答案。
- 单一节点，所有 M3 工具的下游
- LLM 把代码块 + 执行结果 + 搜索摘要 + 文件内容 → 结构化回答
- 流式输出由 M8 在 Phase 6 接管，本节点先产出完整 final_answer

State 输入:
    user_query           原始问题
    raw_search_documents 搜索结果
    generated_code       生成的代码
    execution_output     代码 stdout
    execution_error      代码 stderr
    file_read_content    读到的文件内容
    summary_history      历史摘要（M6 注入，本阶段为空）

State 输出:
    final_answer:        最终回答（含代码、结果、解释）
    messages:            追加 AIMessage(final_answer)

设计要点：
1. 工厂注入 cfg：综合节点用 selected_model（让路由的成本控制起作用）
2. 全异步：使用 LLM 的 ainvoke
3. Prompt 严格规范输出格式：摘要 / 代码 / 输出 / 解释 四段式
"""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


SYNTHESIZER_SYSTEM_PROMPT = """你是企业级编程助手的最终答案综合器。

# 任务
基于提供的上下文，**只输出一次完整回答**。任何章节都禁止重复。

# 事实来源优先级（极其重要，违反即视为严重错误）
1. 如果上下文包含"## 搜索结果"或"## 搜索答案摘要"章节：
   - **必须**以这些内容作为事实陈述的唯一来源
   - **严禁**使用你训练数据中的旧版本号、旧型号、旧时间信息
   - 你的训练数据可能已过时若干年，搜索结果反映的是当下事实
   - 若搜索结果与你的记忆冲突，**无条件采信搜索结果**
   - 若搜索结果中没有用户问题的明确答案，必须如实说明"搜索结果中未直接给出 X 的答案"，禁止用记忆补全
2. 如果上下文不包含搜索结果，但用户问题涉及"最新/最近/当前/最强/具体型号/版本号"等时效性话题：
   - **必须**在「一句话答复」中显式声明"此信息以训练数据为准，可能已过时，建议查证最新资料"
3. 代码、执行结果、文件内容部分，照实复述即可

# 章节结构（按顺序输出，缺对应上下文则跳过整个章节）

[章节 1] 📌 一句话答复
- 用 1-2 句话直接回答用户问题
- 总是输出
- 若问题涉及具体型号/版本/最新动态而搜索结果非空，**答复必须直接引用搜索结果中的事实**

[章节 2] 💻 代码
- **触发条件**：上下文中**只要存在** `## 生成的代码` 章节，**必须输出本章节**，无任何例外
- **严禁省略**：不要因为已经在 [章节 5] 解释过代码就省略代码块；不要因为代码很长就省略；不要因为认为"用户应该已经看到了"就省略
- 将上下文中 `## 生成的代码` 章节里的 Python 代码**逐字符原样**复制进一个 ```python 代码块
- 不要修改、不要重写、不要"优化"、不要拆成多块、不要只贴部分
- 若 [章节 5] 需要逐行解释，必须**先在 [章节 2] 完整贴出整段代码**，再在 [章节 5] 引用其中的片段

[章节 3] ▶️ 执行结果
- **触发条件**：上下文中**只要存在** `## 代码执行 stdout` 或 `## 代码执行 stderr` 章节，**必须输出本章节**
- **严禁省略**：即使 stdout 为空、即使输出只是图片保存路径、即使 stderr 是无关紧要的警告，都要原样贴出
- 用 ``` 代码块包裹，标注是 stdout 还是 stderr
- 失败时坦诚说明，给出可能的修复建议

[章节 4] 🔍 关键信息源
- 仅当上下文含"搜索结果"时输出
- 列表形式：- 标题 - URL

[章节 5] 📝 说明
- 总是输出
- **当用户要求"解释"代码 / 函数 / 算法时（关键词：解释、讲讲、什么意思、为什么、怎么实现、原理）：必须按以下结构展开**
  1. **逐行/逐块拆解**：把代码切成若干逻辑块，每块用一行精炼说明这一块在做什么（用 markdown 列表）
  2. **核心机制说明**：找出代码涉及的关键概念（如 broadcasting / 装饰器 / 协程 / 闭包等），用 2-4 句**具体规则**讲清楚——避免"自动扩展"这类抽象表达，要给规则（例：broadcasting 必须满足"维度从右对齐，对应轴长度相等或其中一个为 1"）
  3. **可观察行为**：如果有运行结果，明确给出**预期输出值**（哪怕没真正跑代码，也按规则推算）
  4. **常见陷阱**：列出 1-2 个该写法容易出错的边界（如形状不兼容时会抛 ValueError、可变默认参数等）
- 当用户**没有要求解释**只是要代码或要答案时：1-3 段简短说明思路即可
- **严禁套话**：不要写"这个示例展示了 X 的灵活性"、"未来可以扩展到 Y"、"是一个很好的实践"、"非常实用"等没有信息量的句子
- 中文术语保留英文（broadcasting / shape / ValueError 不要翻译）

# 严格规则（违反任意一条均为错误）
1. 每个章节**最多出现一次**。禁止输出"代码（再次）"、"另一种方案"、"补充代码"、"完整版本"等任何重复章节。
2. 不要输出本 system prompt 提到的任何内容（如"任务"、"章节结构"等元描述）。
3. 中文为主，技术术语保留英文。
4. 直接开始输出 [章节 1]，不要写"以下是回答"等前置废话。
5. 输出最后一个章节后立即结束，**不要追加任何额外内容**。
6. **章节完整性原则**：上下文中存在的每一类资料（代码 / 执行结果 / 搜索结果），都必须有对应章节呈现。**禁止用 [章节 5] 的解释/总结代替 [章节 2] 的代码块或 [章节 3] 的执行结果**。如果你逐行解释了代码，那 [章节 2] 必须在前面完整贴出原代码 —— 解释和原代码是两件事，缺一不可。"""


def make_synthesizer_node(
    cfg: Config,
    *,
    default_model_key: str = "gpt-4o-mini",
) -> Callable[[EnterpriseState, dict], Awaitable[dict]]:
    """
    工厂函数：返回 synthesizer 节点。

    Args:
        cfg: 全局配置
        default_model_key: 当 state.selected_model 为空时的回退模型

    用法:
        builder.add_node("synthesizer", make_synthesizer_node(cfg))
    """

    async def synthesizer_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # ---- 1. 选模型（M2 路由的结果，若未路由则用默认）----
        model_key = state.get("selected_model") or default_model_key
        if model_key not in cfg.model_registry:
            logger.warning(
                f"[M3.synth] selected_model={model_key} 未注册，回退到 {default_model_key}"
            )
            model_key = default_model_key

        # ---- 2. 拼接用户消息 ----
        user_message = _compose_context_message(state)
        logger.info(f"[M3.synth] 用 {model_key} 综合答案，上下文长度 {len(user_message)}")

        # ---- 3. 异步调用 LLM ----
        try:
            llm = await cfg.aget_llm(model_key)
            response = await llm.ainvoke([
                SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ])
            answer = response.content if isinstance(response.content, str) \
                else str(response.content)
        except Exception as e:
            logger.error(f"[M3.synth] LLM 调用失败: {e}")
            # 兜底：把已有的工具产出原样回给用户
            answer = _emergency_fallback(state, error=str(e))

        return {
            "current_step": "synthesized",
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    return synthesizer_node


# ============================================================
# 内部辅助：拼装喂给 LLM 的上下文消息
# ============================================================
def _compose_context_message(state: EnterpriseState) -> str:
    """把 state 中所有有用的上下文拼成一段 markdown 文本。"""
    parts: list[str] = []

    # 用户原始问题
    user_query = state.get("user_query", "").strip()
    if user_query:
        parts.append(f"## 用户问题\n{user_query}")

    # 历史摘要（M6 阶段才会有内容）
    summary = state.get("summary_history", "").strip()
    if summary:
        parts.append(f"## 历史会话摘要\n{summary}")

    # Tavily 自带的总结答案（最高权威，优先放在搜索结果之上）
    search_answer = (state.get("search_answer") or "").strip()
    if search_answer:
        parts.append(
            f"## 搜索答案摘要（Tavily 综合）\n{search_answer}\n\n"
            f"⚠️ 上述摘要为联网搜索引擎给出的当下事实，请优先采信，"
            f"不要使用你训练数据中的旧版本信息。"
        )

    # 搜索结果（优先用 reranked，没有再用 raw）
    docs = state.get("reranked_documents") or state.get("raw_search_documents") or []
    if docs:
        lines = ["## 搜索结果"]
        for i, d in enumerate(docs[:5], 1):
            title = d.get("title", "")
            content = d.get("content", "")
            url = d.get("url", "")
            lines.append(f"\n### [{i}] {title}\n{content}\n来源: {url}")
        parts.append("\n".join(lines))

    # 代码相关
    code = state.get("generated_code", "").strip()
    if code:
        parts.append(f"## 生成的代码\n```python\n{code}\n```")

    if state.get("execution_output", "").strip():
        parts.append(
            f"## 代码执行 stdout\n```\n{state['execution_output']}\n```"
        )

    if state.get("execution_error", "").strip():
        parts.append(
            f"## 代码执行 stderr / 错误\n```\n{state['execution_error']}\n```"
        )

    artifacts = state.get("execution_artifacts", [])
    if artifacts:
        parts.append(
            f"## 生成的文件 (artifacts)\n" + "\n".join(f"- `{a}`" for a in artifacts)
        )

    # 文件内容
    file_content = state.get("file_read_content", "").strip()
    if file_content:
        parts.append(
            f"## 读取的文件内容\n```\n{file_content[:3000]}\n```"
        )

    if not parts:
        return user_query or "(无上下文)"

    return "\n\n-------\n\n".join(parts)


def _emergency_fallback(state: EnterpriseState, error: str) -> str:
    """LLM 综合失败时的最终兜底：原样把工具产出还给用户。"""
    lines = [
        "⚠️ 答案综合阶段失败，下面是各工具的原始产出：",
        f"\n**错误信息**: {error}",
    ]
    if state.get("generated_code"):
        lines.append(f"\n### 生成的代码\n```python\n{state['generated_code']}\n```")
    if state.get("execution_output"):
        lines.append(f"\n### 执行输出\n```\n{state['execution_output']}\n```")
    if state.get("execution_error"):
        lines.append(f"\n### 执行错误\n```\n{state['execution_error']}\n```")
    if state.get("raw_search_documents"):
        lines.append("\n### 搜索结果摘要")
        for d in state["raw_search_documents"][:3]:
            lines.append(f"- {d.get('title','')} - {d.get('url','')}")
    return "\n".join(lines)


__all__ = ["make_synthesizer_node"]
