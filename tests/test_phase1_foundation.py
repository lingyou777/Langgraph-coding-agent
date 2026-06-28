"""
================================================================
test_phase1_foundation.py
================================================================

Phase 1 验证：config.py 和 state.py 的基础健全性测试。

运行方式：
    cd code/chapter6/Langgraph
    pytest tests/test_phase1_foundation.py -v
    或
    python -m pytest tests/test_phase1_foundation.py -v
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

# 把项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config, ConfigValidationError, ModelSpec, get_config
from enterprise_agent.state import (
    CROSS_TURN_FIELDS,
    PER_TURN_FIELDS,
    EnterpriseState,
    create_initial_state,
    fresh_turn_reset,
)


# ============================================================
# Config 测试
# ============================================================
class TestConfig:
    """验证 Config 加载、模型注册、目录创建等基础能力。"""

    def test_config_instantiation(self):
        """Config 能被无参实例化。"""
        cfg = Config()
        assert cfg is not None
        assert cfg.project_root.exists()

    def test_config_directories_created(self):
        """data_dir 和 sandbox_workspace 应在初始化时自动创建。"""
        cfg = Config()
        assert cfg.data_dir.exists(), f"data_dir 未创建: {cfg.data_dir}"
        assert cfg.sandbox_workspace.exists(), f"sandbox 未创建: {cfg.sandbox_workspace}"

    def test_model_registry_has_two_models(self):
        """模型注册表应包含 gpt-4o-mini 和 gpt-4o。"""
        cfg = Config()
        assert "gpt-4o-mini" in cfg.model_registry
        assert "gpt-4o" in cfg.model_registry

    def test_model_spec_is_frozen(self):
        """ModelSpec 应该是不可变的（frozen dataclass）。"""
        cfg = Config()
        spec = cfg.model_registry["gpt-4o-mini"]
        assert isinstance(spec, ModelSpec)
        with pytest.raises((AttributeError, Exception)):
            spec.name = "hacked"  # type: ignore

    def test_get_config_singleton(self):
        """get_config() 应返回同一个实例（lru_cache）。"""
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_default_thresholds_reasonable(self):
        """默认阈值应在合理范围内。"""
        cfg = Config()
        assert cfg.summarizer_token_threshold > 1000
        assert cfg.correction_max_retries >= 1
        assert cfg.reranker_top_k >= 1
        assert cfg.sandbox_timeout > 0

    def test_validate_returns_list(self):
        """validate() 必须返回 list[str]，没有密钥时应有错误。"""
        cfg = Config()
        # 临时清空 tavily key 来触发错误
        original_key = cfg.tavily_api_key
        cfg.tavily_api_key = ""
        errors = cfg.validate()
        assert isinstance(errors, list)
        assert any("TAVILY" in e for e in errors)
        cfg.tavily_api_key = original_key  # 恢复


# ============================================================
# 严格模式自动校验测试
# ============================================================
class TestStrictMode:
    """验证 __post_init__ 内的自动校验在 strict / 非 strict 下行为正确。"""

    def test_non_strict_with_missing_keys_does_not_raise(self, monkeypatch):
        """
        默认 strict=False 时，即使密钥缺失也不应抛异常（仅 warning 日志）。
        这保证了开发/测试环境照常可用。
        """
        # 清空所有可能的 key，模拟新人初次 clone 项目的情况
        monkeypatch.setenv("OPENAI_API_KEY_GPT", "")
        monkeypatch.setenv("TAVILY_API_KEY", "")
        monkeypatch.setenv("CONFIG_STRICT", "false")

        # 不应抛异常
        cfg = Config()
        assert cfg.strict is False
        # 但 validate 应该能列出错误
        errors = cfg.validate()
        assert len(errors) > 0

    def test_strict_with_missing_keys_raises_config_validation_error(self, monkeypatch):
        """strict=True 且密钥缺失时，必须抛 ConfigValidationError。"""
        monkeypatch.setenv("OPENAI_API_KEY_GPT", "")
        monkeypatch.setenv("TAVILY_API_KEY", "")
        monkeypatch.setenv("CONFIG_STRICT", "true")

        with pytest.raises(ConfigValidationError) as exc_info:
            Config()

        # 错误信息应清晰列出缺失的项
        msg = str(exc_info.value)
        assert "TAVILY" in msg or "API Key" in msg

    def test_strict_with_complete_keys_does_not_raise(self, monkeypatch):
        """strict=True 但密钥完整时，应正常实例化。"""
        monkeypatch.setenv("OPENAI_API_KEY_GPT", "sk-test-dummy")
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-dummy")
        monkeypatch.setenv("CONFIG_STRICT", "true")

        cfg = Config()
        assert cfg.strict is True
        assert cfg.validate() == []  # 校验应通过

    def test_strict_field_is_bool(self, monkeypatch):
        """strict 字段必须是布尔类型（环境变量解析正确）。"""
        monkeypatch.setenv("CONFIG_STRICT", "false")
        cfg1 = Config()
        assert isinstance(cfg1.strict, bool)
        assert cfg1.strict is False

    def test_warning_logged_in_non_strict_mode(self, monkeypatch, caplog):
        """非严格模式下应记录 WARNING 日志（运维可见）。"""
        monkeypatch.setenv("OPENAI_API_KEY_GPT", "")
        monkeypatch.setenv("TAVILY_API_KEY", "")
        monkeypatch.setenv("CONFIG_STRICT", "false")

        import logging
        with caplog.at_level(logging.WARNING):
            Config()

        # 应有 warning 级别的配置校验日志
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) > 0
        assert any("Config" in r.message or "配置" in r.message for r in warnings)


# ============================================================
# 异步 LLM 工厂测试
# ============================================================
class TestAsyncLLMFactory:
    """
    验证 aget_llm 是真异步并返回正确实例。
    用 dummy api_key 避免依赖真实环境变量，让单测可在任何环境跑通。
    """

    def _make_cfg_with_dummy_key(self) -> Config:
        """构造一个带 dummy key 的 Config，用于纯结构性测试。"""
        cfg = Config()
        # 给所有模型注入假 key，让 ChatOpenAI 实例化能通过
        for key, spec in cfg.model_registry.items():
            cfg.model_registry[key] = ModelSpec(
                name=spec.name,
                api_key=spec.api_key or "sk-dummy-test-key",
                base_url=spec.base_url,
                temperature=spec.temperature,
                max_tokens=spec.max_tokens,
                timeout=spec.timeout,
            )
        return cfg

    @pytest.mark.asyncio
    async def test_aget_llm_is_coroutine(self):
        """aget_llm 必须是协程函数。"""
        cfg = self._make_cfg_with_dummy_key()
        coro = cfg.aget_llm("gpt-4o-mini")
        assert asyncio.iscoroutine(coro)
        llm = await coro
        assert llm is not None

    @pytest.mark.asyncio
    async def test_aget_llm_unknown_model_raises(self):
        """未知模型 key 应抛 ValueError。"""
        cfg = Config()
        with pytest.raises(ValueError):
            await cfg.aget_llm("nonexistent-model")

    @pytest.mark.asyncio
    async def test_aget_llm_two_models_distinct(self):
        """两个模型实例应不同。"""
        cfg = self._make_cfg_with_dummy_key()
        mini = await cfg.aget_llm("gpt-4o-mini")
        full = await cfg.aget_llm("gpt-4o")
        assert mini is not full


# ============================================================
# State 测试
# ============================================================
class TestEnterpriseState:
    """验证 State schema 和初始状态工厂。"""

    def test_create_initial_state_returns_dict(self):
        """初始状态必须是 dict。"""
        state = create_initial_state("hello", thread_id="test-1", turn=1)
        assert isinstance(state, dict)

    def test_initial_state_has_messages(self):
        """初始状态必须包含 messages 字段，且第一条是用户消息。"""
        state = create_initial_state("hello", thread_id="test-1")
        assert "messages" in state
        assert len(state["messages"]) == 1
        assert state["messages"][0].content == "hello"

    def test_initial_state_default_flags(self):
        """关键的布尔标志位应有合理默认。"""
        state = create_initial_state("test", thread_id="t")
        # 安全标志默认为 True（后续节点判定）
        assert state["input_safe"] is True
        assert state["output_safe"] is True
        # 工具执行默认为 False
        assert state["search_executed"] is False
        assert state["code_executed"] is False
        # 自愈计数器默认为 0
        assert state["retry_count"] == 0
        assert state["max_retries_reached"] is False

    def test_initial_state_metadata(self):
        """元数据字段：thread_id、turn_number、timestamp。"""
        state = create_initial_state("q", thread_id="abc", turn=5)
        assert state["thread_id"] == "abc"
        assert state["turn_number"] == 5
        assert state["user_query"] == "q"
        assert "timestamp_start" in state


# ============================================================
# fresh_turn_reset 跨轮重置测试
# ============================================================
class TestFreshTurnReset:
    """
    专项测试：解决跨轮 stale 状态污染问题。

    关键不变式:
        1. fresh_turn_reset() 必须重置所有 PER_TURN_FIELDS
        2. fresh_turn_reset() 不能包含任何 CROSS_TURN_FIELDS
        3. PER_TURN_FIELDS 和 CROSS_TURN_FIELDS 互斥不重叠
    """

    def test_returns_dict(self):
        result = fresh_turn_reset()
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_covers_all_per_turn_fields(self):
        """白名单中的每个字段必须出现在重置 dict 中（防止漏字段）。"""
        result = fresh_turn_reset()
        missing = [f for f in PER_TURN_FIELDS if f not in result]
        assert not missing, f"fresh_turn_reset 漏了这些 per-turn 字段: {missing}"

    def test_does_not_touch_cross_turn_fields(self):
        """跨轮字段绝不能出现在重置 dict 中（否则会清空对话历史/摘要）。"""
        result = fresh_turn_reset()
        forbidden = [f for f in CROSS_TURN_FIELDS if f in result]
        assert not forbidden, (
            f"fresh_turn_reset 错误地试图重置跨轮字段: {forbidden}。"
            f"这会清空对话历史/摘要！"
        )

    def test_per_turn_and_cross_turn_no_overlap(self):
        """白名单和黑名单不能有交集（防止字段分类错误）。"""
        overlap = set(PER_TURN_FIELDS) & set(CROSS_TURN_FIELDS)
        assert not overlap, f"字段同时出现在 PER_TURN 和 CROSS_TURN: {overlap}"

    def test_clears_pollution_flags(self):
        """关键场景：模拟跨轮污染，确认 reset 真的能清理。"""
        # 模拟 Turn 1 留下的脏状态
        polluted_state = {
            "search_executed": True,
            "code_executed": True,
            "execution_plan": [{"step": 1, "action": "search"}],
            "tools_needed": ["search", "code"],
            "retry_count": 3,
            "last_error": "previous turn timeout",
            # 跨轮字段
            "messages": ["msg1", "msg2"],
            "summary_history": "previous summary",
            "thread_id": "session-001",
        }

        # 用 reset 合并
        reset = fresh_turn_reset()
        merged = {**polluted_state, **reset}

        # per-turn 字段应被清零
        assert merged["search_executed"] is False
        assert merged["code_executed"] is False
        assert merged["execution_plan"] == []
        assert merged["tools_needed"] == []
        assert merged["retry_count"] == 0
        assert merged["last_error"] == ""

        # 跨轮字段应保留
        assert merged["messages"] == ["msg1", "msg2"]
        assert merged["summary_history"] == "previous summary"
        assert merged["thread_id"] == "session-001"

    def test_default_values_have_correct_types(self):
        """默认值类型必须正确（避免下游 type error）。"""
        result = fresh_turn_reset()

        # bool 字段
        for f in ("input_safe", "output_safe", "search_executed", "code_executed",
                  "execution_success", "file_op_success", "max_retries_reached",
                  "summary_needed", "rerank_skipped", "need_regenerate"):
            assert isinstance(result[f], bool), f"{f} 应为 bool, 实为 {type(result[f])}"

        # list 字段
        for f in ("execution_plan", "tools_needed", "search_keywords",
                  "raw_search_documents", "execution_artifacts",
                  "reranked_documents", "rerank_scores"):
            assert isinstance(result[f], list), f"{f} 应为 list, 实为 {type(result[f])}"

        # str 字段
        for f in ("user_query", "generated_code", "execution_output", "last_error",
                  "current_step", "final_answer"):
            assert isinstance(result[f], str), f"{f} 应为 str"

        # int 字段
        for f in ("retry_count", "token_count"):
            assert isinstance(result[f], int), f"{f} 应为 int"

    def test_create_initial_state_uses_fresh_turn_reset(self):
        """create_initial_state 应基于 fresh_turn_reset 构造，
        确保两者的 per-turn 字段保持一致。"""
        state = create_initial_state("test", thread_id="t1", turn=1)
        reset = fresh_turn_reset()

        # 所有 per-turn 字段都应出现在 initial state 中
        for f in PER_TURN_FIELDS:
            assert f in state, f"create_initial_state 缺少 per-turn 字段: {f}"

        # 跨轮字段也应有合理初值
        assert "messages" in state
        assert "summary_history" in state
        assert state["summary_history"] == ""


# ============================================================
# 顶层 main 模式（让脚本可直接 python 跑）
# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
