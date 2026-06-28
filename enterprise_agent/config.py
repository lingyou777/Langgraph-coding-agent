"""
================================================================
enterprise_agent.config
================================================================

集中式配置管理：所有 API 密钥、模型注册、阈值、路径都在此处。

设计原则：
1. 单例模式 — 通过 get_config() 获取全局唯一 Config 实例
2. 注入式 — 节点函数接收 config 参数，便于 A/B 测试和单测
3. 全异步 — get_llm() 返回 async-first 的 ChatOpenAI 实例
4. 懒加载 — 重对象（LLM 客户端、Reranker）按需初始化
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# ============================================================
# 加载 .env 文件
# ============================================================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# ============================================================
# 模块级 logger（配置校验等运行时事件用）
# ============================================================
logger = logging.getLogger(__name__)


# ============================================================
# 自定义异常
# ============================================================
class ConfigValidationError(ValueError):
    """严格模式下，配置校验失败时抛出的专用异常。"""
    pass


# ============================================================
# 模型注册表
# ============================================================
@dataclass(frozen=True)
class ModelSpec:
    """单个模型的配置规范，frozen=True 防止运行时被修改。"""
    name: str            # 模型 ID，如 "gpt-4o-mini"
    api_key: str         # API Key
    base_url: str        # API Base URL（兼容代理）
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    timeout: float = 60.0


# ============================================================
# 主配置类
# ============================================================
@dataclass
class Config:
    """ Agent 全局配置。"""

    # ------ 路径 ------
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)
    data_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / "data")
    sandbox_workspace: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "enterprise_agent" / "sandbox" / "workspace"
    )

    # ------ M5: memory检查点 ------
    checkpoint_backend: str = field(
        default_factory=lambda: os.getenv("CHECKPOINT_BACKEND", "sqlite")
    )
    sqlite_db_path: str = field(
        default_factory=lambda: os.getenv("SQLITE_DB_PATH", "data/checkpoints.db")
    )
    pg_config: dict = field(default_factory=lambda: {
        "host": os.getenv("PG_HOST", "localhost"),
        "port": int(os.getenv("PG_PORT", "5432")),
        "dbname": os.getenv("PG_DBNAME", "langgraph"),
        "user": os.getenv("PG_USER", "postgres"),
        "password": os.getenv("PG_PASSWORD", ""),
    })

    # ------ M1: 护栏 ------
    enable_llama_guard: bool = field(
        default_factory=lambda: os.getenv("ENABLE_LLAMA_GUARD", "false").lower() == "true"
    )
    guard_max_input_length: int = field(
        default_factory=lambda: int(os.getenv("GUARD_MAX_INPUT_LENGTH", "2000"))
    )

    # ------ M4: 重排序 ------
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    )
    reranker_device: str = field(
        default_factory=lambda: os.getenv("RERANKER_DEVICE", "cpu")
    )
    reranker_top_k: int = field(
        default_factory=lambda: int(os.getenv("RERANKER_TOP_K", "3"))
    )

    # ------ M6: 上下文窗口摘要与截断 ------
    summarizer_token_threshold: int = field(
        default_factory=lambda: int(os.getenv("SUMMARIZER_TOKEN_THRESHOLD", "3000"))
    )
    summarizer_keep_recent: int = field(
        default_factory=lambda: int(os.getenv("SUMMARIZER_KEEP_RECENT", "4"))
    )

    # ------ M7: 自愈 ------
    correction_max_retries: int = field(
        default_factory=lambda: int(os.getenv("CORRECTION_MAX_RETRIES", "3"))
    )

    # ------ M3: 代码沙箱 ------
    sandbox_timeout: int = field(
        default_factory=lambda: int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "30"))
    )

    # ------ Tavily ------
    tavily_api_key: str = field(
        default_factory=lambda: os.getenv("TAVILY_API_KEY", "")
    )
    tavily_max_results: int = field(
        default_factory=lambda: int(os.getenv("TAVILY_MAX_RESULTS", "10"))
    )
    tavily_timeout: float = field(
        default_factory=lambda: float(os.getenv("TAVILY_TIMEOUT_SECONDS", "15.0"))
    )

    # ------ 流式输出 ------
    stream_enabled: bool = field(
        default_factory=lambda: os.getenv("STREAM_ENABLED", "true").lower() == "true"
    )

    # ------ 校验行为开关 ------
    # strict=True   → __post_init__ 检测到缺失关键配置时直接抛 ConfigValidationError
    # strict=False  → 仅记录 WARNING 日志，便于开发/测试环境
    # 通过 .env 的 CONFIG_STRICT=true 在生产环境启用 fail-fast
    strict: bool = field(
        default_factory=lambda: os.getenv("CONFIG_STRICT", "false").lower() == "true"
    )

    # ------ 模型注册表 ------
    model_registry: dict = field(default_factory=dict)#每次调用生成专属空字典

    def __post_init__(self) -> None:
        """初始化：建目录、注册模型、自动校验。"""
        # ---- 1. 确保目录存在 ----
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox_workspace.mkdir(parents=True, exist_ok=True)

        # ---- 2. 注册模型 ----
        api_key = os.getenv("OPENAI_API_KEY_GPT", "")
        base_url = os.getenv("OPENAI_BASE_URL_GPT", "https://api.openai.com/v1")

        self.model_registry = {
            "gpt-4o-mini": ModelSpec(
                name=os.getenv("MODEL_NAME_GPT_MINI", "gpt-4o-mini"),
                api_key=api_key,
                base_url=base_url,
                temperature=0.7,
            ),
            "gpt-4o": ModelSpec(
                name=os.getenv("MODEL_NAME_GPT_FULL", "gpt-4o"),
                api_key=api_key,
                base_url=base_url,
                temperature=0.3,  # 复杂任务用低温度收敛随机性
            ),
        }

        # ---- 3. 自动校验（fail-fast 或 warning） ----
        errors = self.validate()
        if errors:
            err_lines = "\n  - ".join(errors)
            msg = f"[Config] 配置校验发现 {len(errors)} 个问题:\n  - {err_lines}"
            if self.strict:
                # 严格模式：直接拒绝启动，符合生产环境 fail-fast 原则
                raise ConfigValidationError(msg)
            else:
                # 宽松模式：只警告，不影响开发/测试
                logger.warning(
                    msg + "\n  (当前 strict=False，仅警告。生产环境建议在 .env 设置 CONFIG_STRICT=true)"
                )

    # ============================================================
    # LLM 工厂方法（异步友好）
    # ============================================================
    async def aget_llm(self, model_key: str = "gpt-4o-mini") -> ChatOpenAI:
        """
        异步获取 LLM 客户端。
        ChatOpenAI 本身的初始化是同步的，但所有调用方法（ainvoke / astream）都是异步的。
        我们用 async def 包装是为了未来扩展（如异步加载远程配置）保留接口。
        """
        if model_key not in self.model_registry:
            raise ValueError(
                f"未知模型 key: {model_key}。可选: {list(self.model_registry.keys())}"
            )
        spec = self.model_registry[model_key]#解耦转换
        return ChatOpenAI(
            model=spec.name,
            api_key=spec.api_key,
            base_url=spec.base_url,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            timeout=spec.timeout,
        )

    def get_llm_sync(self, model_key: str = "gpt-4o-mini") -> ChatOpenAI:
        """同步版本，仅用于初始化阶段或测试。"""
        if model_key not in self.model_registry:
            raise ValueError(f"未知模型 key: {model_key}")
        spec = self.model_registry[model_key]
        return ChatOpenAI(
            model=spec.name,
            api_key=spec.api_key,
            base_url=spec.base_url,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            timeout=spec.timeout,
        )

    # ============================================================
    # 校验
    # ============================================================
    def validate(self) -> list[str]:
        """启动时校验关键配置。返回错误列表，空列表表示通过。"""
        errors = []

        if not self.tavily_api_key:
            errors.append("缺失 TAVILY_API_KEY")

        for key, spec in self.model_registry.items():
            if not spec.api_key:
                errors.append(f"模型 {key} 缺失 API Key")

        if self.checkpoint_backend not in ("sqlite", "postgres"):
            errors.append(
                f"非法 CHECKPOINT_BACKEND: {self.checkpoint_backend}（应为 sqlite 或 postgres）"
            )

        return errors


# ============================================================
# 全局单例
# ============================================================
@lru_cache(maxsize=1)
def get_config() -> Config:
    """获取全局唯一 Config 实例（懒加载 + 缓存）。"""
    return Config()


__all__ = ["Config", "ModelSpec", "ConfigValidationError", "get_config"]
