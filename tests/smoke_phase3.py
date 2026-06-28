"""
Phase 3 真实端到端冒烟测试：调用真实 LLM + 沙箱 + 综合输出。
仅用作手动验证（不计入 pytest 套件，因为依赖外部服务）。

用法:
    python tests/smoke_phase3.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

# Windows 控制台默认 GBK，强制 UTF-8 才能打印中文 + emoji
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import get_config
from enterprise_agent.graph import compile_graph
from enterprise_agent.modules.m5_checkpointer import (
    create_checkpointer,
    make_thread_config,
)
from enterprise_agent.state import create_initial_state


logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
for noisy in ("httpx", "httpcore", "openai", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


async def main():
    cfg = get_config()
    print("=== Phase 3 端到端冒烟测试 ===\n")
    print(f"模型: {list(cfg.model_registry.keys())}")
    print(f"沙箱: {cfg.sandbox_workspace}")
    print(f"Checkpointer: {cfg.checkpoint_backend}\n")

    async with create_checkpointer(cfg) as cp:
        graph = compile_graph(cfg, checkpointer=cp)
        thread_id = "smoke-phase3"
        run_cfg = make_thread_config(thread_id)

        question = "帮我写一个 Python 函数，计算斐波那契数列前 10 项并打印"
        print(f"🧑 用户: {question}\n")

        state = create_initial_state(question, thread_id=thread_id)
        await graph.ainvoke(state, config=run_cfg)

        final = await graph.aget_state(run_cfg)
        v = final.values

        print(f"\n{'='*60}")
        print(f"工具调用: {v.get('tools_needed')}")
        print(f"代码执行: {'✅' if v.get('execution_success') else '❌'}")
        print(f"\n--- 生成的代码 ---")
        print(v.get('generated_code', '(无)'))
        print(f"\n--- 执行输出 ---")
        print(v.get('execution_output', '(无)'))
        print(f"\n--- 最终回答 ---")
        print(v.get('final_answer', '(无)'))
        print('='*60)


if __name__ == "__main__":
    asyncio.run(main())
