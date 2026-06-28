"""
================================================================
m3_task_planner.py — Module 3.A: 任务理解与执行规划
================================================================

职责：把用户的自然语言请求拆解为结构化执行计划。
- LLM 解析用户意图
- 决定需要哪些工具（search / code / file 子集）
- 生成步骤清单 execution_plan
- 提取搜索关键词 / 代码任务描述 / 文件路径，写回 state 给后续工具节点消费

State 输入:
    messages: 历史对话（最后一条 HumanMessage 是当前请求）

State 输出:
    user_query:        从最新 HumanMessage 抽取的原始问题
    tools_needed:      ["search" | "code" | "file"] 的子集
    execution_plan:    步骤清单
    plan_reasoning:    规划理由（可解释性）
    search_keywords:   若需搜索，提取的关键词
    file_read_path:    若需读文件，从用户输入提取
    last_error:        若 LLM 输出无法解析，记录原文便于调试

设计要点：
1. 工厂注入 cfg + 模型 key，可单独 A/B 测试不同模型做规划
2. 失败兜底：JSON 解析失败时，退化为"全局搜索 + 代码执行"双工具
3. 全异步：使用 LLM 的 ainvoke
"""

from __future__ import annotations

import json
import logging
import re
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


PLANNER_SYSTEM_PROMPT = """你是企业级智能编程助手的任务规划器。

可用工具：
- "search": 调用 Tavily 搜索引擎查询文档/案例/最新动态。当用户需要查阅资料、对比方案、查最新版本时使用。
- "code":   生成并在沙箱内执行 Python 代码。当用户需要计算、画图、跑数据分析、写函数验证时使用。
- "file":   读写本地文件。仅当用户明确给出了文件路径时使用。

给定一个用户请求，以严格的 JSON 格式输出（不要 markdown 包裹，不要任何额外文字），形如：

{
  "user_intent": "用一句话总结用户想做的事",
  "tools_needed": ["search", "code"],
  "execution_plan": [
    {"step": 1, "action": "search", "params": {"query": "..."}, "expected_output": "..."},
    {"step": 2, "action": "code",   "params": {"task": "..."},  "expected_output": "..."}
  ],
  "search_keywords": ["关键词1", "关键词2"],
  "file_read_path": "",
  "reasoning": "为什么选这些工具，每步在解决什么问题"
}

规则：
- tools_needed 必须是上述工具的子集，可以是空列表（仅当用户问简单概念时）
- search_keywords 只在 tools_needed 含 "search" 时填，否则 []
- file_read_path 只在 tools_needed 含 "file" 且用户给了路径时填，否则 ""
- 多工具组合的常见模式：
  * 纯写代码 → ["code"]
  * 纯查资料 → ["search"]
  * 查资料+写示例代码 → ["search", "code"]
  * 调研+实现 → ["search", "code"]
- 输出必须是合法 JSON，不要包含注释或解释

# search_keywords 生成准则（极其重要）
1. **每个元素是一个完整、独立、可单独搜索的查询**，不是关键词碎片
   - 错误：["OpenAI", "Anthropic", "最强模型"]
   - 正确：["OpenAI 2026 旗舰模型 最新型号", "Anthropic Claude 2026 最强模型 最新型号"]
2. **当问题涉及多个并列实体（多个公司、多个产品、多个版本对比）时，必须拆分为多个独立查询**，每个实体一条
   - 例："比较 GPT-5 和 Claude Opus 4 的区别" → ["GPT-5 模型 能力 评测", "Claude Opus 4 模型 能力 评测"]
   - 例："OpenAI 和 Anthropic 最强模型分别是什么" → ["OpenAI 2025 最强模型 型号", "Anthropic 2025 最强模型 型号"]
3. 涉及"最新/最近/当前/最强"等时效性词时，**必须**在查询中加入年份（如 2025）以提升搜索精度
4. 单实体问题 1 个查询即可；多实体问题最多拆 4 个查询，避免无意义膨胀
5. 涉及"最新/最强/最近/当前/具体型号/具体版本"的问题，**必须**把 search 放进 tools_needed"""


def make_planner_node(
    cfg: Config,
    *,
    model_key: str = "gpt-4o-mini",
) -> Callable[[EnterpriseState, dict], Awaitable[dict]]:
    """
    工厂函数：返回 task_planner 节点。

    Args:
        cfg: 全局配置
        model_key: 用哪个模型做规划（默认 mini，规划本身不需要顶级模型）

    用法:
        builder.add_node("task_planner", make_planner_node(cfg))
    """

    async def task_planner_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # ---- 1. 提取最新用户消息 ----
        user_query = _extract_latest_user_message(state)
        if not user_query:
            logger.warning("[M3.planner] 未在 messages 中找到 HumanMessage")
            return {
                "current_step": "plan_failed",
                "last_error": "messages 中没有用户消息",
                "last_error_type": "planner_input",
                "tools_needed": [],
                "execution_plan": [],
            }

        logger.info(f"[M3.planner] 规划: {user_query[:80]}...")

        # ---- 2. 调用 LLM 生成规划 ----
        llm = await cfg.aget_llm(model_key)
        try:
            response = await llm.ainvoke([
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=user_query),
            ])
            plan_dict = _parse_plan_json(response.content)
        except Exception as e:
            logger.error(f"[M3.planner] LLM 调用或解析失败: {e}")
            plan_dict = _fallback_plan(user_query, error=str(e))

        # ---- 3. 写回 state ----
        return {
            "current_step": "planned",
            "user_query": user_query,
            "tools_needed": plan_dict.get("tools_needed", []),
            "execution_plan": plan_dict.get("execution_plan", []),
            "plan_reasoning": plan_dict.get("reasoning", ""),
            "search_keywords": plan_dict.get("search_keywords", []),
            "file_read_path": plan_dict.get("file_read_path", ""),
            # 给图打个面包屑：规划阶段产生的 AI 消息
            "messages": [AIMessage(
                content=f"📋 规划完成：{plan_dict.get('user_intent', user_query[:50])}\n"
                        f"   将调用工具: {plan_dict.get('tools_needed', []) or '(无)'}"
            )],
        }

    return task_planner_node


# ============================================================
# 内部辅助
# ============================================================
def _extract_latest_user_message(state: EnterpriseState) -> str:
    """从 messages 中倒序找最近一条 HumanMessage。"""
    messages = state.get("messages", []) or []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    # 兜底：用 state.user_query（首轮 create_initial_state 已经填好）
    return state.get("user_query", "") or ""


# 用于剥掉 LLM 偶尔包出来的 ```json ... ``` 围栏
_JSON_FENCE_PATTERN = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
)          #```匹配反引号，(?:json)将json当作非捕获组，?前面的内容可有可无，\s*匹配零个或多个空白字符，\{与\}匹配{与}，.*?非贪婪匹配


def _parse_plan_json(raw: str) -> dict:
    """
    解析 LLM 返回的 JSON 计划。失败时抛 ValueError。

    容错策略：
    - 直接 json.loads
    - 失败则尝试剥 markdown 围栏后再 json.loads
    - 仍失败则尝试用正则抓第一个 { ... } 块
    """
    text = (raw or "").strip()

    # 直接尝试
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 剥离 markdown 围栏
    m = _JSON_FENCE_PATTERN.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # 抓第一个完整的 { ... } 块
    brace_start = text.find("{")#找不到"{"会返回-1
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidate = text[brace_start:brace_end + 1]#切片是左闭右开，右边要加一才能补充完整
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法解析为 JSON: {text[:200]}")


def _fallback_plan(user_query: str, error: str = "") -> dict:
    """
    LLM 解析失败时的保守降级：
    - 让两个工具都跑（最大化拿到信息）
    - 关键词就用原文
    """
    return {
        "user_intent": user_query[:120],
        "tools_needed": ["search", "code"],
        "execution_plan": [
            {"step": 1, "action": "search",
             "params": {"query": user_query}, "expected_output": "相关资料"},
            {"step": 2, "action": "code",
             "params": {"task": user_query}, "expected_output": "示例代码"},
        ],
        "search_keywords": [user_query],
        "file_read_path": "",
        "reasoning": f"LLM 规划解析失败，使用降级方案（{error[:80]}）。",
    }


__all__ = ["make_planner_node"]
