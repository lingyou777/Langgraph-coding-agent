"""
================================================================
m3_code_executor.py — Module 3.D: Python 代码沙箱执行
================================================================

职责：让 LLM 生成 Python 代码，在隔离的子进程沙箱内执行，捕获输出/错误/产物。
- 用 asyncio.create_subprocess_exec 真异步启动子进程
- 工作目录 = sandbox/workspace（与项目隔离）
- 超时强制 kill（避免死循环）
- 自动捕获生成的图片/CSV 等 artifacts

State 输入:
    user_query / execution_plan: planner 给出的代码任务
    last_error / generated_code: M7 自愈循环传入的修正上下文（首次为空）

State 输出:
    generated_code:       LLM 生成的 Python 代码
    execution_output:     stdout
    execution_error:      stderr / 异常信息
    execution_success:    True/False
    execution_artifacts:  执行后新出现的文件路径列表
    code_executed:        True

设计要点：
1. 子进程隔离 + 超时：subprocess + asyncio.wait_for
2. 沙箱目录快照：执行前后对比文件列表得到 artifacts
3. 工厂注入 cfg：超时时间、沙箱路径都从 config 读
4. 全异步：包括 LLM 生成代码、子进程执行、文件 I/O
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import textwrap
import uuid
from pathlib import Path
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from enterprise_agent.config import Config
from enterprise_agent.state import EnterpriseState

logger = logging.getLogger(__name__)


CODE_GEN_SYSTEM_PROMPT = """你是一个企业级 Python 编程助手，负责根据用户需求生成可直接执行的 Python 代码。

要求：
1. 输出**纯 Python 代码**，不要 markdown 围栏，不要任何自然语言解释
2. 代码必须自包含、能在干净的 Python 解释器里直接运行
3. 标准库优先；若需要 numpy / pandas / matplotlib 这类常见库，直接 import 即可（沙箱已装）
4. 计算结果必须 print 出来（沙箱通过 stdout 拿结果）
5. 若画图，使用 matplotlib 并 savefig 到当前目录的 'output.png'，而不是 plt.show()
6. 不要使用 input() / 不要尝试连接外网 / 不要执行系统命令
7. 错误处理用 try/except，避免整个脚本崩溃

如果上下文给出了**前一次执行的错误信息**，分析原因后输出修正后的完整代码（不是 patch）。
"""

# 从 LLM 输出剥 ```python ... ``` 围栏
_PY_FENCE_PATTERN = re.compile(
    r"```(?:python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE
)


def make_code_executor_node(
    cfg: Config,
    *,
    model_key: str = "gpt-4o-mini",
) -> Callable[[EnterpriseState, dict], Awaitable[dict]]:
    """
    工厂函数：返回 code_executor 节点。

    Args:
        cfg: 全局配置（提供沙箱路径、超时）
        model_key: 用哪个模型生成代码

    用法:
        builder.add_node("code_executor", make_code_executor_node(cfg))
    """

    async def code_executor_node(
        state: EnterpriseState,
        config: Optional[RunnableConfig] = None,
    ) -> dict:
        if "code" not in state.get("tools_needed", []):
            logger.debug("[M3.code] tools_needed 不含 'code'，跳过")
            return {"current_step": "code_skipped"}

        # ---- 1. 生成代码（异步 LLM 调用）----
        try:
            code = await _generate_code(state, cfg, model_key)
        except Exception as e:
            logger.error(f"[M3.code] 代码生成失败: {e}")
            return {
                "current_step": "code_failed",
                "code_executed": True,
                "generated_code": "",
                "execution_success": False,
                "execution_error": f"代码生成失败: {e}",
                "last_error": f"代码生成失败: {e}",
                "last_error_type": "code_gen",
            }

        if not code.strip():
            logger.warning("[M3.code] LLM 返回空代码")
            return {
                "current_step": "code_failed",
                "code_executed": True,
                "generated_code": "",
                "execution_success": False,
                "execution_error": "LLM 未生成有效代码",
                "last_error": "LLM 未生成有效代码",
                "last_error_type": "code_gen",
            }

        # ---- 2. 沙箱执行 ----
        result = await _run_in_sandbox(
            code=code,
            workspace=cfg.sandbox_workspace,
            timeout=cfg.sandbox_timeout,
        )

        # ---- 3. 拼装返回 ----
        result_message = (
            "✅ 代码执行成功" if result["success"]
            else f"❌ 代码执行失败: {result['error'][:200]}"
        )

        out: dict = {
            "current_step": "code_done" if result["success"] else "code_failed",
            "code_executed": True,
            "generated_code": code,
            "execution_output": result["stdout"],
            "execution_error": result["error"],
            "execution_success": result["success"],
            # artifacts 累加（自愈循环可能跑多次）
            "execution_artifacts": (
                state.get("execution_artifacts", []) + result["artifacts"]
            ),
            "messages": [AIMessage(content=result_message)],
        }

        if not result["success"]:
            out["last_error"] = result["error"]
            # 区分语法错误和运行时错误，方便 M7 自愈针对性处理
            out["last_error_type"] = (
                "code_syntax" if "SyntaxError" in result["error"]
                else "code_runtime"
            )

        return out

    return code_executor_node


# ============================================================
# 内部辅助：LLM 生成代码
# ============================================================
async def _generate_code(
    state: EnterpriseState,
    cfg: Config,
    model_key: str,
) -> str:
    """让 LLM 根据任务（以及可选的修正上下文）生成代码。

    优先用 state.selected_model（M2 路由结果）；
    若未路由或路由的 key 不在 registry，则回退到工厂注入的 model_key。
    这样路由的"降本"效果能覆盖到代码生成环节。
    """
    routed = state.get("selected_model")
    effective_key = (
        routed if routed and routed in cfg.model_registry else model_key
    )
    llm = await cfg.aget_llm(effective_key)

    user_task = state.get("user_query", "")

    # 若是自愈重试，喂入上次的代码 + 错误，让 LLM 修复
    last_code = state.get("generated_code", "")
    last_error = state.get("last_error", "")
    retry_count = state.get("retry_count", 0)

    user_msg_parts = [f"任务：{user_task}"]
    if retry_count > 0 and last_code and last_error:
        user_msg_parts.append(
            f"\n上次生成的代码:\n```python\n{last_code}\n```"
            f"\n执行报错（请分析并修复）:\n{last_error}\n"
        )
    user_message = "\n".join(user_msg_parts)

    response = await llm.ainvoke([
        SystemMessage(content=CODE_GEN_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    raw = response.content if isinstance(response.content, str) else str(response.content)
    return _strip_code_fence(raw)


def _strip_code_fence(text: str) -> str:
    """剥掉 ```python ... ``` 围栏，返回纯代码。"""
    text = (text or "").strip()
    m = _PY_FENCE_PATTERN.search(text)
    if m:
        return m.group(1).strip()
    # 没有围栏，按原文返回
    return text


# ============================================================
# 内部辅助：沙箱执行
# ============================================================
async def _run_in_sandbox(
    *,
    code: str,
    workspace: Path,
    timeout: int,
) -> dict:
    """
    在子进程里跑代码，带超时和文件快照对比 artifacts。

    返回:
        {
            "success": bool,
            "stdout": str,
            "error": str,           # stderr 或异常信息
            "artifacts": list[str], # 新增的文件相对路径
        }
    """
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    # 1. 执行前快照（沙箱内已存在的文件，用于差分得到 artifacts）
    before_files = _snapshot_dir(workspace)

    # 2. 把代码写到沙箱里的临时 .py
    script_name = f"__run_{uuid.uuid4().hex[:8]}.py"
    script_path = workspace / script_name
    script_path.write_text(code, encoding="utf-8")

    # 3. 异步启动子进程
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-X", "utf8",      # 强制 UTF-8 输出
            str(script_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(workspace),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except Exception as e:
        return _cleanup_and_return(
            script_path, success=False,
            stdout="", error=f"子进程启动失败: {e}", artifacts=[],
        )

    # 4. 等待，带超时
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        return _cleanup_and_return(
            script_path, success=False,
            stdout="", error=f"代码执行超时（>{timeout}s），已强制终止",
            artifacts=[],
        )

    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    success = proc.returncode == 0

    # 5. 找出新生成的文件作为 artifacts
    after_files = _snapshot_dir(workspace)
    new_files = [
        str(p.relative_to(workspace))
        for p in after_files - before_files
        if p != script_path  # 排除执行脚本本身
    ]

    return _cleanup_and_return(
        script_path,
        success=success,
        stdout=stdout,
        error=stderr if not success else "",
        artifacts=new_files,
    )


def _snapshot_dir(directory: Path) -> set[Path]:
    """返回目录下所有文件的 Path 集合（递归一层够用）。"""
    if not directory.exists():
        return set()
    return {p for p in directory.iterdir() if p.is_file()}


def _cleanup_and_return(
    script_path: Path,
    *,
    success: bool,
    stdout: str,
    error: str,
    artifacts: list[str],
) -> dict:
    """删除临时脚本，返回结果 dict。"""
    try:
        if script_path.exists():
            script_path.unlink()
    except Exception:
        pass
    return {
        "success": success,
        "stdout": stdout,
        "error": error,
        "artifacts": artifacts,
    }


__all__ = ["make_code_executor_node"]
