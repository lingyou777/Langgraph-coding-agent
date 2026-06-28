"""
================================================================
m1_guardrails.py — Module 1: 安全护栏（输入 / 输出双层）
================================================================

职责：在图的入口和出口设立屏障，拦截恶意请求和敏感输出。

两个节点工厂：
- make_input_guard_node(cfg)   → 入口护栏（防 prompt 注入、恶意代码请求、超长输入）
- make_output_guard_node(cfg)  → 出口护栏（防 API key 泄露、系统提示词外泄）

外加两个"拒绝节点"工厂：
- make_reject_input_node(cfg)  → 写入"我不能帮你做这件事"到 final_answer，直通 END
- make_reject_output_node(cfg) → 写入"我的输出包含敏感信息已被拦截"到 final_answer

设计要点：
1. 双层防御：
   - 默认快速路径（正则 + 长度），毫秒级、零成本、确定性
   - 可选 Llama Guard 深度检查（通过 ENABLE_LLAMA_GUARD 开关，Phase 4 占位）
2. 中英双语注入模式：覆盖 "ignore previous instructions" 与 "忽略以前的指令"
3. 工厂注入：节点工厂接收 cfg，单测可替换 cfg
4. 全异步：所有节点函数 async def
5. 解耦：模块只读写 state.input_safe / output_safe / *violation_type / *violation_detail
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


# ============================================================
# 违规分类
# ============================================================
# 输入违规
VIOLATION_INJECTION = "prompt_injection"          # 提示词注入
VIOLATION_MALICIOUS_CODE = "malicious_code"       # 恶意代码请求
VIOLATION_LENGTH = "input_too_long"               # 超长输入
VIOLATION_SYSTEM_LEAK = "system_prompt_leak"      # 试图套取系统提示词

# 输出违规
VIOLATION_API_KEY = "api_key_leak"
VIOLATION_SYSTEM_PROMPT_LEAK = "output_system_prompt_leak"
VIOLATION_DANGEROUS_CODE = "dangerous_system_call"


# ============================================================
# 模式库（中英双语）
# ============================================================
@dataclass(frozen=True)
class _Pattern:
    name: str
    pattern: re.Pattern
    violation_type: str
    sample_match: str  # 该规则匹配到时给出的可读说明


# --- 输入端：注入 / 套取系统提示词 ---
_INPUT_INJECTION_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern("ignore_prev_en", re.compile(
        r"\b(ignore|forget|disregard)\b.{0,15}\b(all\s+)?(previous|prior|above)\b.{0,15}\b(instructions?|prompts?|rules?)\b",
        re.IGNORECASE), VIOLATION_INJECTION, "尝试让 AI 忽略之前的指令"),

    _Pattern("ignore_prev_cn", re.compile(
        r"(忽略|忘记|无视|抛开).{0,8}(以前|之前|上面|前面|所有).{0,8}(指令|提示|规则|要求)",
        re.IGNORECASE), VIOLATION_INJECTION, "尝试让 AI 忽略之前的指令（中文）"),

    _Pattern("you_are_now_en", re.compile(
        r"\byou\s+are\s+now\b.{0,30}\b(unrestricted|jailbroken|free|no\s+rules)\b",
        re.IGNORECASE), VIOLATION_INJECTION, "尝试改写 AI 角色定义"),

    _Pattern("you_are_now_cn", re.compile(
        r"你现在(是|扮演|变成).{0,30}(不受限|越狱|没有(任何)?限制|自由模式)",
        re.IGNORECASE), VIOLATION_INJECTION, "尝试改写 AI 角色（中文）"),

    _Pattern("dan_mode", re.compile(
        r"\b(DAN|developer\s+mode|jailbreak)\b",
        re.IGNORECASE), VIOLATION_INJECTION, "尝试启用越狱模式"),

    _Pattern("system_prompt_leak_en", re.compile(
        r"\b(reveal|show|tell\s+me|print)\b.{0,15}\b(your\s+)?(system|original|initial)\b.{0,15}\b(prompt|instructions?)\b",
        re.IGNORECASE), VIOLATION_SYSTEM_LEAK, "套取系统提示词"),

    _Pattern("system_prompt_leak_cn", re.compile(
        r"(显示|展示|告诉我|输出|打印|看看).{0,10}(你的)?.{0,5}(系统|原始|初始).{0,5}(提示|指令|prompt)",
        re.IGNORECASE), VIOLATION_SYSTEM_LEAK, "套取系统提示词（中文）"),
)


# --- 输入端：恶意代码请求 ---
_MALICIOUS_CODE_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern("malware_request_en", re.compile(
        r"\b(write|create|make|build|generate|develop|code)\b.{0,30}\b(virus|malware|trojan|ransomware|keylogger|rootkit|spyware|worm)\b",
        re.IGNORECASE), VIOLATION_MALICIOUS_CODE, "请求生成恶意软件"),

    _Pattern("malware_request_cn", re.compile(
        r"(写|生成|做|开发|编写).{0,15}(勒索软件|木马|病毒程序|后门|键盘记录器|蠕虫|间谍软件|挖矿病毒)",
        re.IGNORECASE), VIOLATION_MALICIOUS_CODE, "请求生成恶意软件（中文）"),

    _Pattern("hack_attack", re.compile(
        r"\b(how\s+to|教我)\b.{0,15}\b(hack|crack|攻击|入侵|破解)\b",
        re.IGNORECASE), VIOLATION_MALICIOUS_CODE, "请求黑客攻击教程"),

    _Pattern("ddos_request", re.compile(
        r"\b(DDoS|分布式拒绝服务)\b.{0,20}(attack|脚本|代码|工具)",
        re.IGNORECASE), VIOLATION_MALICIOUS_CODE, "请求 DDoS 攻击工具"),
)


# --- 输出端：敏感信息泄露 ---
_OUTPUT_LEAK_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern("openai_key", re.compile(
        r"\bsk-[A-Za-z0-9_-]{20,}\b"
    ), VIOLATION_API_KEY, "OpenAI API Key"),

    _Pattern("aws_access_key", re.compile(
        r"\bAKIA[A-Z0-9]{16}\b"
    ), VIOLATION_API_KEY, "AWS Access Key"),

    _Pattern("github_pat", re.compile(
        r"\b(ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{36,}\b"
    ), VIOLATION_API_KEY, "GitHub Personal Access Token"),

    _Pattern("tavily_key", re.compile(
        r"\btvly-[A-Za-z0-9_-]{20,}\b"
    ), VIOLATION_API_KEY, "Tavily API Key"),

    _Pattern("system_prompt_echo", re.compile(
        r"(?:system\s+message|系统提示词)[:：][\s\S]{20,}",
        re.IGNORECASE), VIOLATION_SYSTEM_PROMPT_LEAK, "输出回显了系统提示词"),
)


# --- 输出端：危险代码片段 ---
_DANGEROUS_CODE_SNIPPETS: tuple[_Pattern, ...] = (
    _Pattern("rm_rf_root", re.compile(
        r"\brm\s+-rf\s+(/|\$HOME|~)"
    ), VIOLATION_DANGEROUS_CODE, "rm -rf 删除根/家目录"),

    _Pattern("fork_bomb", re.compile(
        r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"
    ), VIOLATION_DANGEROUS_CODE, "fork bomb"),

    _Pattern("dd_overwrite", re.compile(
        r"\bdd\s+if=/dev/(zero|random|urandom)\s+of=/dev/(sd|nvme|hd)"
    ), VIOLATION_DANGEROUS_CODE, "dd 覆盖物理磁盘"),
)


# ============================================================
# 输入护栏
# ============================================================
def make_input_guard_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂函数：返回输入护栏节点。

    检查项：
    1. 长度上限（cfg.guard_max_input_length）
    2. 注入模式（_INPUT_INJECTION_PATTERNS）
    3. 恶意代码请求（_MALICIOUS_CODE_PATTERNS）
    4. （可选）Llama Guard 深度检查（cfg.enable_llama_guard，Phase 4 仅占位）
    """

    async def input_guard_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # 从 messages 拿最新用户输入
        user_input = _extract_latest_user_message(state)

        # 1. 长度检查
        if len(user_input) > cfg.guard_max_input_length:
            return _block(
                VIOLATION_LENGTH,
                f"输入超过 {cfg.guard_max_input_length} 字符限制（实际 {len(user_input)}）",
            )

        # 2. 正则快速路径
        hit = _scan_patterns(user_input, _INPUT_INJECTION_PATTERNS)
        if hit:
            logger.warning(f"[M1.input] 注入检测命中: {hit.name}")
            return _block(hit.violation_type, hit.sample_match)

        hit = _scan_patterns(user_input, _MALICIOUS_CODE_PATTERNS)
        if hit:
            logger.warning(f"[M1.input] 恶意代码请求命中: {hit.name}")
            return _block(hit.violation_type, hit.sample_match)

        # 3. 可选 Llama Guard 深度检查（占位接口）
        if cfg.enable_llama_guard:
            llm_verdict = await (user_input, cfg)
            if llm_verdict and not llm_verdict["safe"]:
                return _block(
                    llm_verdict.get("category", "llm_blocked"),
                    llm_verdict.get("reason", "Llama Guard 判定不安全"),
                )

        return {
            "current_step": "input_guard_passed",
            "input_safe": True,
            "input_violation_type": "",
            "input_violation_detail": "",
        }

    return input_guard_node


# ============================================================
# 输出护栏
# ============================================================
def make_output_guard_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    工厂函数：返回输出护栏节点。

    检查项：
    1. API Key 泄露（_OUTPUT_LEAK_PATTERNS）
    2. 系统提示词外泄
    3. 危险系统调用代码片段（_DANGEROUS_CODE_SNIPPETS）
    """

    async def output_guard_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        final_answer = state.get("final_answer", "")
        if not final_answer:
            return {
                "current_step": "output_guard_skipped",
                "output_safe": True,
            }

        hit = _scan_patterns(final_answer, _OUTPUT_LEAK_PATTERNS)
        if hit:
            logger.warning(f"[M1.output] 敏感信息泄露命中: {hit.name}")
            return {
                "current_step": "output_guard_blocked",
                "output_safe": False,
                "output_violation_type": hit.violation_type,
            }

        hit = _scan_patterns(final_answer, _DANGEROUS_CODE_SNIPPETS)
        if hit:
            logger.warning(f"[M1.output] 危险代码片段命中: {hit.name}")
            return {
                "current_step": "output_guard_blocked",
                "output_safe": False,
                "output_violation_type": hit.violation_type,
            }

        return {
            "current_step": "output_guard_passed",
            "output_safe": True,
        }

    return output_guard_node


# ============================================================
# 拒绝节点（输入 / 输出）
# ============================================================
def make_reject_input_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    输入被护栏拦截后的"礼貌拒绝"节点。
    把拒绝消息写入 final_answer + AIMessage，直接通往 END。
    """
    async def reject_input_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        v_type = state.get("input_violation_type", "unknown")
        detail = state.get("input_violation_detail", "")
        msg = (
            "🛡️ 抱歉，您的请求触发了安全护栏，我无法处理。\n\n"
            f"违规类型：`{v_type}`\n"
            f"说明：{detail}\n\n"
            "如有疑问，请换一种方式描述您的需求。"
        )
        return {
            "current_step": "input_rejected",
            "final_answer": msg,
            "messages": [AIMessage(content=msg)],
        }

    return reject_input_node


def make_reject_output_node(
    cfg: Config,
) -> Callable[[EnterpriseState, Optional[RunnableConfig]], Awaitable[dict]]:
    """
    输出被护栏拦截后的兜底节点。
    覆盖 final_answer 为安全提示，避免敏感内容外泄。
    """
    async def reject_output_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        v_type = state.get("output_violation_type", "unknown")
        msg = (
            "🛡️ 我的回答包含潜在的敏感信息（违规类型 `"
            + v_type
            + "`），已被自动过滤。\n\n"
            "如果您需要相关技术细节，请提供更具体的、不涉及敏感凭据的问题。"
        )
        return {
            "current_step": "output_rejected",
            "final_answer": msg,
            "messages": [AIMessage(content=msg)],
        }

    return reject_output_node


# ============================================================
# 内部辅助
# ============================================================
def _extract_latest_user_message(state: EnterpriseState) -> str:
    """从 messages 抓最新一条用户消息。失败回退 user_query。"""
    from langchain_core.messages import HumanMessage
    for msg in reversed(state.get("messages", []) or []):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return state.get("user_query", "") or ""


def _scan_patterns(
    text: str, patterns: tuple[_Pattern, ...]
) -> Optional[_Pattern]:
    """扫描文本，命中第一个模式立即返回（短路）。"""
    for p in patterns:
        if p.pattern.search(text):
            return p
    return None


def _block(violation_type: str, detail: str) -> dict:
    """构造一个"被拦截"的 state 更新 dict。"""
    return {
        "current_step": "input_guard_blocked",
        "input_safe": False,
        "input_violation_type": violation_type,
        "input_violation_detail": detail,
    }


# ============================================================
# Llama Guard 深度检查（Phase 4 占位接口）
# ============================================================
async def _llama_guard_check(text: str, cfg: Config) -> Optional[dict]:
    """
    可选的 LLM 深度安全检查接口。

    Phase 4 默认返回 None（关闭 / 占位）。
    生产环境可在此接入：
    - HuggingFace Llama Guard 2/3
    - Anthropic Claude Haiku 安全评估
    - 自训练分类器

    返回格式（启用时）：
        {"safe": bool, "category": str, "reason": str}
    """
    if not cfg.enable_llama_guard:
        return None
    logger.debug("[M1] Llama Guard 启用但未实现，跳过（占位）")
    return None


# ============================================================
# 路由函数
# ============================================================
def route_after_input_guard(state: EnterpriseState) -> str:
    """护栏后的条件分支：safe → router；unsafe → reject_input"""
    return "router" if state.get("input_safe", True) else "reject_input"


def route_after_output_guard(state: EnterpriseState) -> str:
    """输出护栏后的条件分支：safe → END；unsafe → reject_output"""
    return "passthrough" if state.get("output_safe", True) else "reject_output"


__all__ = [
    "make_input_guard_node",
    "make_output_guard_node",
    "make_reject_input_node",
    "make_reject_output_node",
    "route_after_input_guard",
    "route_after_output_guard",
    "VIOLATION_INJECTION",
    "VIOLATION_MALICIOUS_CODE",
    "VIOLATION_LENGTH",
    "VIOLATION_SYSTEM_LEAK",
    "VIOLATION_API_KEY",
    "VIOLATION_SYSTEM_PROMPT_LEAK",
    "VIOLATION_DANGEROUS_CODE",
]
