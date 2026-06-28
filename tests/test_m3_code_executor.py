"""
================================================================
test_m3_code_executor.py
================================================================

代码执行器单测：使用真实的 subprocess 沙箱，但通过 mock LLM
避免依赖 OpenAI API。

覆盖:
1. 跳过：tools_needed 不含 'code'
2. 正常：mock LLM 输出代码 → 执行成功 → 捕获 stdout
3. 语法错误：last_error_type = "code_syntax"
4. 运行时错误：last_error_type = "code_runtime"
5. 超时：被 kill，返回失败
6. artifacts 捕获：代码生成新文件被识别
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config
from enterprise_agent.modules.m3_code_executor import make_code_executor_node


# ============================================================
# Helper：构造 mock LLM
# ============================================================
def _make_mock_llm(content: str):
    """返回一个 mock LLM，其 ainvoke 总是返回带指定 content 的响应。"""
    fake_response = MagicMock()
    fake_response.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=fake_response)
    return llm


@pytest.fixture
def sandbox_cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.project_root = tmp_path
    cfg.sandbox_workspace = tmp_path / "sandbox"
    cfg.sandbox_workspace.mkdir(parents=True, exist_ok=True)
    cfg.sandbox_timeout = 10  # 单测用短超时
    return cfg


@pytest.fixture
def patch_llm(monkeypatch):
    """monkeypatch Config.aget_llm 的工厂。"""
    def _patch(content: str):
        async def fake_aget_llm(self, model_key="gpt-4o-mini"):
            return _make_mock_llm(content)
        monkeypatch.setattr(Config, "aget_llm", fake_aget_llm)
    return _patch


# ============================================================
# 跳过逻辑
# ============================================================
@pytest.mark.asyncio
async def test_skipped_when_code_not_in_tools(sandbox_cfg):
    node = make_code_executor_node(sandbox_cfg)
    out = await node({"tools_needed": ["search"]}, {})
    assert out["current_step"] == "code_skipped"


# ============================================================
# 正常执行
# ============================================================
@pytest.mark.asyncio
async def test_simple_code_executes_successfully(sandbox_cfg, patch_llm):
    patch_llm("print('hello from agent')")

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "say hello"},
        {},
    )
    assert out["execution_success"] is True
    assert out["code_executed"] is True
    assert "hello from agent" in out["execution_output"]
    assert out["execution_error"] == ""
    assert out["generated_code"] == "print('hello from agent')"


@pytest.mark.asyncio
async def test_code_with_markdown_fence_is_stripped(sandbox_cfg, patch_llm):
    """LLM 偶尔会包 ```python ... ```, 节点应自动剥掉。"""
    patch_llm("```python\nprint('fenced')\n```")

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "test"}, {}
    )
    assert out["execution_success"] is True
    assert "fenced" in out["execution_output"]
    assert out["generated_code"] == "print('fenced')"


# ============================================================
# 语法错误
# ============================================================
@pytest.mark.asyncio
async def test_syntax_error_classified_correctly(sandbox_cfg, patch_llm):
    patch_llm("def broken(:\n    pass")  # 故意的语法错

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "broken"}, {}
    )
    assert out["execution_success"] is False
    assert out["last_error_type"] == "code_syntax"
    assert "SyntaxError" in out["execution_error"]


# ============================================================
# 运行时错误
# ============================================================
@pytest.mark.asyncio
async def test_runtime_error_classified_correctly(sandbox_cfg, patch_llm):
    patch_llm("raise RuntimeError('boom')")

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "raise"}, {}
    )
    assert out["execution_success"] is False
    assert out["last_error_type"] == "code_runtime"
    assert "boom" in out["execution_error"]


# ============================================================
# 超时
# ============================================================
@pytest.mark.asyncio
async def test_infinite_loop_killed_by_timeout(sandbox_cfg, patch_llm):
    # 把超时调到极短
    sandbox_cfg.sandbox_timeout = 2
    patch_llm("import time\nwhile True: time.sleep(0.1)")

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "loop"}, {}
    )
    assert out["execution_success"] is False
    assert "超时" in out["execution_error"]


# ============================================================
# Artifacts 捕获
# ============================================================
@pytest.mark.asyncio
async def test_generated_file_captured_as_artifact(sandbox_cfg, patch_llm):
    patch_llm("with open('result.txt','w') as f: f.write('done')")

    node = make_code_executor_node(sandbox_cfg)
    out = await node(
        {"tools_needed": ["code"], "user_query": "make file"}, {}
    )
    assert out["execution_success"] is True
    assert "result.txt" in out["execution_artifacts"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
