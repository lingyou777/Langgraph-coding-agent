"""
================================================================
m3_file_tool.py — Module 3.E: 文件读写工具节点
================================================================

职责：读取用户指定的项目文件、写入沙箱目录。
- 使用 aiofiles 异步 I/O，不阻塞事件循环
- 写操作仅允许写入 sandbox/workspace 目录（避免污染项目）
- 读操作：相对路径相对于 project_root 解析

State 输入:
    file_read_path:   要读的文件（相对 project_root 或绝对路径）
    file_write_path:  要写到的文件名（相对 sandbox/workspace）
    file_write_content: 待写入内容

State 输出:
    file_read_content:  读到的内容（最大截断 50KB 防爆 token）
    file_op_success:    操作是否全部成功
    last_error:         若失败，记录错误（供 M7 自愈使用）

设计要点：
- 工厂函数 make_file_tool_node(cfg) 注入 Config 依赖
- skip 逻辑：tools_needed 里没有 "file" 直接 no-op 通过
- 写沙箱化：拒绝写到 ../ 或绝对路径，只能写 sandbox/workspace 内
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Awaitable, Callable, Optional

import aiofiles
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)

# 单文件最大读取量（防止一次性塞爆 LLM 上下文）
MAX_READ_BYTES = 50 * 1024  # 50 KB


def make_file_tool_node(
    cfg: Config,
) -> Callable[[EnterpriseState, dict], Awaitable[dict]]:
    """
    工厂函数：返回 file_tool 节点的异步实现。

    用法:
        builder.add_node("file_tool", make_file_tool_node(cfg))
    """

    async def file_tool_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        # ---- 跳过判断 ----
        if "file" not in state.get("tools_needed", []):
            logger.debug("[M3.file] tools_needed 不含 'file'，跳过")
            return {"current_step": "file_skipped"}

        read_path = state.get("file_read_path", "").strip()
        write_path = state.get("file_write_path", "").strip()
        write_content = state.get("file_write_content", "")

        result: dict = {"current_step": "file_done"}

        # ---- 读操作 ----
        if read_path:
            try:
                content = await _safe_read(read_path, cfg)
                result["file_read_content"] = content
                result["file_op_success"] = True
                logger.info(f"[M3.file] 读取成功: {read_path} ({len(content)} 字符)")
            except Exception as e:
                msg = f"读取文件失败: {read_path} → {e}"
                logger.error(f"[M3.file] {msg}")
                result["file_op_success"] = False
                result["last_error"] = msg
                result["last_error_type"] = "file_io"
                return result

        # ---- 写操作 ----
        if write_path and write_content:
            try:
                actual_path = await _safe_write(write_path, write_content, cfg)
                result["file_write_path"] = str(actual_path)
                result["file_op_success"] = True
                logger.info(f"[M3.file] 写入成功: {actual_path}")
            except Exception as e:
                msg = f"写入文件失败: {write_path} → {e}"
                logger.error(f"[M3.file] {msg}")
                result["file_op_success"] = False
                result["last_error"] = msg
                result["last_error_type"] = "file_io"

        # 既没读也没写：planner 声明了 'file' 工具但未提供任何路径
        # → 契约违规，必须记为失败，避免下游误判 + 静默吞 bug
        if not read_path and not write_path:
            msg = (
                "planner 在 tools_needed 含 'file' 但未提供 "
                "file_read_path / file_write_path，无法执行文件操作"
            )
            logger.warning(f"[M3.file] {msg}")
            result["current_step"] = "file_failed"
            result["file_op_success"] = False
            result["last_error"] = msg
            result["last_error_type"] = "file_input"

        return result

    return file_tool_node


# ============================================================
# 内部辅助：安全的文件读写
# ============================================================
async def _safe_read(path_str: str, cfg: Config) -> str:
    """
    异步读取文件。
    - 相对路径相对于 project_root 解析
    - 大文件自动截断到 MAX_READ_BYTES
    - 不允许读取 .env / 含密钥的文件名
    """
    path = Path(path_str)
    if not path.is_absolute():
        path = cfg.project_root / path
    path = path.resolve()

    # 安全检查：拒绝读取明显的敏感文件
    forbidden_names = {".env", "credentials.json", "secrets.json", "id_rsa"}
    if path.name in forbidden_names:
        raise PermissionError(f"拒绝读取敏感文件: {path.name}")

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"路径是目录而非文件: {path}")

    async with aiofiles.open(path, mode="r", encoding="utf-8", errors="replace") as f:
        content = await f.read(MAX_READ_BYTES + 1)

    truncated = len(content) > MAX_READ_BYTES
    if truncated:
        content = content[:MAX_READ_BYTES] + f"\n\n... [截断, 文件超过 {MAX_READ_BYTES} 字节]"

    return content


async def _safe_write(path_str: str, content: str, cfg: Config) -> Path:
    """
    异步写入文件。
    - 强制写入到 sandbox/workspace/ 子目录内（防止逃逸）
    - 自动创建父目录
    """
    sandbox = cfg.sandbox_workspace.resolve()

    # 拼到 sandbox 内
    target = (sandbox / path_str).resolve()

    # 防御：解析后必须仍在 sandbox 内（防 ../../etc/passwd）
    try:
        target.relative_to(sandbox)
    except ValueError:
        raise PermissionError(
            f"非法写入路径: {path_str} 解析后超出沙箱目录 {sandbox}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(target, mode="w", encoding="utf-8") as f:
        await f.write(content)

    return target


__all__ = ["make_file_tool_node"]
