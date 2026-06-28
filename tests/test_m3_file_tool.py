"""
================================================================
test_m3_file_tool.py
================================================================

文件工具节点的单测，全部使用真实 aiofiles + 临时目录，无需 mock。

覆盖:
1. 跳过：tools_needed 不含 'file' 直接 no-op
2. 读取存在的文件
3. 写入到沙箱
4. 拒绝读取敏感文件 (.env / credentials.json)
5. 拒绝写入沙箱外 (../etc/passwd 之类)
6. 大文件自动截断
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config, ModelSpec
from enterprise_agent.modules.m3_file_tool import (
    MAX_READ_BYTES,
    make_file_tool_node,
)


# ============================================================
# fixtures
# ============================================================
@pytest.fixture
def sandbox_cfg(tmp_path: Path) -> Config:
    """构造一个把 sandbox 重定向到临时目录的 Config。"""
    cfg = Config()
    cfg.project_root = tmp_path
    cfg.sandbox_workspace = tmp_path / "sandbox"
    cfg.sandbox_workspace.mkdir(parents=True, exist_ok=True)
    return cfg


# ============================================================
# 跳过逻辑
# ============================================================
class TestSkipBehavior:
    @pytest.mark.asyncio
    async def test_skipped_when_file_not_in_tools(self, sandbox_cfg):
        node = make_file_tool_node(sandbox_cfg)
        out = await node({"tools_needed": ["search", "code"]}, {})
        assert out["current_step"] == "file_skipped"
        assert "file_op_success" not in out

    @pytest.mark.asyncio
    async def test_file_in_tools_but_no_paths_records_failure(self, sandbox_cfg):
        """
        契约违规场景：planner 声明了 'file' 工具，但既没给 file_read_path
        也没给 file_write_path。

        本测试守卫一个静默 bug：
        - 错误做法：默认设 file_op_success=True，让 planner 的提取漏洞被掩盖
        - 正确做法：标记失败 + last_error_type='file_input'，让下游和日志看到
        """
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {
                "tools_needed": ["file"],   # 声明要用 file
                "file_read_path": "",       # 但没给读路径
                "file_write_path": "",      # 也没给写路径
            },
            {},
        )
        # 必须报告失败
        assert out["file_op_success"] is False, (
            "声明了 file 工具但没给路径时，必须记为失败而非成功"
        )
        # 错误类型必须是 file_input（区别于 file_io 真正的 I/O 错误）
        assert out["last_error_type"] == "file_input"
        # 错误信息要可定位（提到 planner / file_read_path）
        assert "planner" in out["last_error"]
        assert out["current_step"] == "file_failed"


# ============================================================
# 读取行为
# ============================================================
class TestRead:
    @pytest.mark.asyncio
    async def test_read_existing_file(self, sandbox_cfg, tmp_path):
        # 准备一个文件
        target = tmp_path / "demo.txt"
        target.write_text("hello world", encoding="utf-8")

        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {
                "tools_needed": ["file"],
                "file_read_path": "demo.txt",  # 相对路径
            },
            {},
        )
        assert out["file_op_success"] is True
        assert out["file_read_content"] == "hello world"

    @pytest.mark.asyncio
    async def test_read_nonexistent_file_records_error(self, sandbox_cfg):
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {"tools_needed": ["file"], "file_read_path": "nope.txt"},
            {},
        )
        assert out["file_op_success"] is False
        assert "last_error" in out
        assert "不存在" in out["last_error"]

    @pytest.mark.asyncio
    async def test_read_forbidden_filename(self, sandbox_cfg, tmp_path):
        secret = tmp_path / ".env"
        secret.write_text("API_KEY=secret123", encoding="utf-8")
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {"tools_needed": ["file"], "file_read_path": ".env"},
            {},
        )
        assert out["file_op_success"] is False
        assert "敏感" in out["last_error"]

    @pytest.mark.asyncio
    async def test_read_truncates_large_file(self, sandbox_cfg, tmp_path):
        big = tmp_path / "big.txt"
        # 生成超过限制的内容
        big.write_text("A" * (MAX_READ_BYTES + 5000), encoding="utf-8")
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {"tools_needed": ["file"], "file_read_path": "big.txt"},
            {},
        )
        assert out["file_op_success"] is True
        assert "截断" in out["file_read_content"]


# ============================================================
# 写入行为
# ============================================================
class TestWrite:
    @pytest.mark.asyncio
    async def test_write_to_sandbox(self, sandbox_cfg):
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {
                "tools_needed": ["file"],
                "file_write_path": "result.txt",
                "file_write_content": "hello",
            },
            {},
        )
        assert out["file_op_success"] is True
        # 真实文件应在 sandbox 里
        target = sandbox_cfg.sandbox_workspace / "result.txt"
        assert target.exists()
        assert target.read_text(encoding="utf-8") == "hello"

    @pytest.mark.asyncio
    async def test_write_rejects_path_traversal(self, sandbox_cfg):
        node = make_file_tool_node(sandbox_cfg)
        out = await node(
            {
                "tools_needed": ["file"],
                "file_write_path": "../../etc/passwd",
                "file_write_content": "evil",
            },
            {},
        )
        assert out["file_op_success"] is False
        assert "非法" in out["last_error"] or "沙箱" in out["last_error"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
