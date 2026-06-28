"""
================================================================
test_phase3_graph.py
================================================================

Phase 3 端到端图测试：把 6 个 M3 模块装配为图，
通过 mock LLM 跑通完整链路，验证：

1. 图能 compile（节点/边都注册成功）
2. 仅 code 任务：planner → code → synthesizer
3. 仅 search 任务：planner → search → synthesizer
4. 多工具：planner → search → code → synthesizer
5. 持久化：搭配 SqliteSaver 跑完后能从 checkpointer 读出 final_answer
6. 跨轮重置：第二轮的 search_executed 不会沿用第一轮的 True

测试不依赖任何外部 API（全 mock）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage

from enterprise_agent.config import Config
from enterprise_agent.graph import compile_graph
from enterprise_agent.modules.m5_checkpointer import (
    create_checkpointer,
    make_thread_config,
)


# ============================================================
# 全局 mock：让 LLM 调用根据 system prompt 关键词产出不同响应
# ============================================================
def _make_smart_mock_llm():
    """
    根据传入的 messages 智能返回响应：
    - planner 系统提示词 → 返回结构化 JSON
    - code 生成系统提示词 → 返回简单 print 代码
    - synthesizer 系统提示词 → 返回综合答案
    """
    async def smart_ainvoke(messages):
        sys_prompt = ""
        user_msg = ""
        for m in messages:
            cls_name = type(m).__name__
            if cls_name == "SystemMessage":
                sys_prompt = m.content
            elif cls_name == "HumanMessage":
                user_msg = m.content

        fake = MagicMock()

        # 路由器（M2，Phase 4 加入）
        if "任务复杂度分类器" in sys_prompt or '"complexity"' in sys_prompt:
            # 简单地把所有任务都判为 simple，方便测试稳定
            fake.content = json.dumps({
                "complexity": "simple",
                "reasoning": "test default",
            })
            return fake

        # 规划器
        if "任务规划器" in sys_prompt or "tools_needed" in sys_prompt:
            # 根据用户请求决定 tools
            tools = []
            keywords = []
            if "搜" in user_msg or "查" in user_msg or "search" in user_msg.lower():
                tools.append("search")
                keywords = [user_msg[:30]]
            if "代码" in user_msg or "函数" in user_msg or "code" in user_msg.lower() \
                    or "写" in user_msg:
                tools.append("code")
            if not tools:
                tools = ["code"]

            fake.content = json.dumps({
                "user_intent": user_msg[:50],
                "tools_needed": tools,
                "execution_plan": [],
                "search_keywords": keywords,
                "file_read_path": "",
                "reasoning": "test plan",
            })
            return fake

        # 代码生成器
        if "Python 编程助手" in sys_prompt or "纯 Python 代码" in sys_prompt:
            fake.content = "print('mock execution result')"
            return fake

        # 综合器
        if "答案综合器" in sys_prompt:
            fake.content = "🤖 mock 综合答案"
            return fake

        # 默认
        fake.content = "default"
        return fake

    llm = MagicMock()
    llm.ainvoke = AsyncMock(side_effect=smart_ainvoke)
    return llm


@pytest.fixture
def patch_llm_globally(monkeypatch):
    """patch Config.aget_llm 让所有节点都用 smart mock。"""
    async def fake_aget_llm(self, model_key="gpt-4o-mini"):
        return _make_smart_mock_llm()
    monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)


@pytest.fixture
def patch_tavily(monkeypatch):
    """绕过真实 Tavily：返回固定文档列表。"""
    async def fake_do_search(client, query, *, max_results, timeout):
        return [
            {"title": "Doc1", "content": "搜索结果内容1", "url": "https://a.com", "score": 0.9},
            {"title": "Doc2", "content": "搜索结果内容2", "url": "https://b.com", "score": 0.8},
        ]
    import enterprise_agent.modules.m3_search_tool as mod
    monkeypatch.setattr(mod, "_do_search", fake_do_search)


@pytest.fixture
def cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.project_root = tmp_path
    cfg.sandbox_workspace = tmp_path / "sandbox"
    cfg.sandbox_workspace.mkdir(parents=True, exist_ok=True)
    cfg.sandbox_timeout = 10
    cfg.tavily_api_key = "fake-key"
    cfg.checkpoint_backend = "sqlite"
    cfg.sqlite_db_path = str(tmp_path / "checkpoints.db")
    return cfg


# ============================================================
# 1. 编译 sanity
# ============================================================
class TestGraphCompiles:
    def test_compile_without_checkpointer(self, cfg, patch_llm_globally):
        graph = compile_graph(cfg, checkpointer=None)
        assert graph is not None

    @pytest.mark.asyncio
    async def test_compile_with_checkpointer(self, cfg, patch_llm_globally):
        async with create_checkpointer(cfg) as cp:
            graph = compile_graph(cfg, checkpointer=cp)
            assert graph is not None


# ============================================================
# 2. 端到端：纯 code 任务
# ============================================================
class TestEndToEndCodeOnly:
    @pytest.mark.asyncio
    async def test_code_only_pipeline(self, cfg, patch_llm_globally, patch_tavily):
        async with create_checkpointer(cfg) as cp:
            graph = compile_graph(cfg, checkpointer=cp)
            run_cfg = make_thread_config("test-code-only")

            from enterprise_agent.state import create_initial_state
            state = create_initial_state(
                "帮我写个 Python 函数计算阶乘",
                thread_id="test-code-only",
            )
            await graph.ainvoke(state, config=run_cfg)

            final = await graph.aget_state(run_cfg)
            v = final.values
            assert v["code_executed"] is True
            assert v["search_executed"] is False
            assert "mock 综合答案" in v["final_answer"]


# ============================================================
# 3. 端到端：纯 search 任务
# ============================================================
class TestEndToEndSearchOnly:
    @pytest.mark.asyncio
    async def test_search_only_pipeline(self, cfg, patch_llm_globally, patch_tavily):
        async with create_checkpointer(cfg) as cp:
            graph = compile_graph(cfg, checkpointer=cp)
            run_cfg = make_thread_config("test-search-only")

            from enterprise_agent.state import create_initial_state
            state = create_initial_state(
                "查一下 LangGraph 1.0 的最新动态",
                thread_id="test-search-only",
            )
            await graph.ainvoke(state, config=run_cfg)

            final = await graph.aget_state(run_cfg)
            v = final.values
            assert v["search_executed"] is True
            assert len(v["raw_search_documents"]) > 0


# ============================================================
# 4. 跨轮重置（核心 Bug 验证）
# ============================================================
class TestCrossTurnReset:
    @pytest.mark.asyncio
    async def test_turn2_does_not_inherit_turn1_search_executed(
        self, cfg, patch_llm_globally, patch_tavily
    ):
        """
        关键场景：
        - Turn 1: 搜索任务，结束后 search_executed=True
        - Turn 2: 仅 code 任务（不需要 search）
        - 期望：Turn 2 进入 code 节点时，search_executed 已被重置为 False
        """
        async with create_checkpointer(cfg) as cp:
            graph = compile_graph(cfg, checkpointer=cp)
            thread_id = "test-cross-turn"
            run_cfg = make_thread_config(thread_id)

            # ---- Turn 1: 搜索 ----
            from enterprise_agent.state import create_initial_state
            t1 = create_initial_state(
                "查一下 Python 是什么",
                thread_id=thread_id, turn=1,
            )
            await graph.ainvoke(t1, config=run_cfg)
            after_t1 = (await graph.aget_state(run_cfg)).values
            assert after_t1["search_executed"] is True

            # ---- Turn 2: 仅写代码（不该再搜索）----
            await graph.ainvoke(
                {"messages": [HumanMessage(content="帮我写个函数")]},
                config=run_cfg,
            )
            after_t2 = (await graph.aget_state(run_cfg)).values
            # search_executed 在 Turn 2 中应是 False（reset 节点清掉了）
            assert after_t2["search_executed"] is False, (
                "跨轮污染！Turn 2 不应继承 Turn 1 的 search_executed=True"
            )
            # 而 code_executed 应是 True
            assert after_t2["code_executed"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
