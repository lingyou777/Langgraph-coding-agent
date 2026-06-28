"""
================================================================
main.py — 企业级 Agent 的异步 CLI 入口
================================================================

启动方式:
    cd code/chapter6/Langgraph
    python -m enterprise_agent.main

行为:
    1. 加载 .env，构造 Config 实例
    2. 启动 SqliteSaver（持久化检查点）
    3. 编译 LangGraph
    4. 进入异步 REPL：每行输入触发一轮 graph.ainvoke
    5. 输出最终 final_answer + 元数据（成本、耗时）

设计要点:
- 全异步：asyncio.run 驱动主循环，input() 用 to_thread 包装防止阻塞 loop
- thread_id 持续：同一会话用同一 thread_id，让 checkpointer 真正记忆
- 节点级进度提示：用 graph.astream 拿每步状态，给出"正在搜索..."等反馈
- Phase 6 会在此处接入 M8 流式 token 输出
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import uuid
from pathlib import Path

# 把项目根加入 sys.path（直接 python main.py 也能跑）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage

from enterprise_agent.config import Config, ConfigValidationError, get_config
from enterprise_agent.graph import compile_graph
from enterprise_agent.modules.m5_checkpointer import (
    create_checkpointer,
    make_thread_config,
)
from enterprise_agent.modules.m8_streaming import stream_graph
from enterprise_agent.state import create_initial_state


# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,#INFO及以上的信息都会被日志记录
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",#%(name)s为责任人名称，表明是哪个模块报出的信息
    datefmt="%H:%M:%S",
)
# 抑制 langchain / httpx 等的过度日志
for noisy in ("httpx", "httpcore", "openai", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)#将noisy包的日志门槛设置为warning级别，只有这个及以上级别的日志才会被拉出来

logger = logging.getLogger("enterprise_agent.main")


# ============================================================
# 终端样式（轻量级，避免引入 rich 依赖）
# ============================================================
class _Style:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    #\033代表ESC键，意思是要下达硬件渲染指令了，0m复位，1m加粗高亮。2m暗淡
    GREEN = "\033[32m"
    BLUE = "\033[34m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    CYAN = "\033[36m"

    @staticmethod
    def cyan(s: str) -> str: return f"{_Style.CYAN}{s}{_Style.RESET}"
    @staticmethod
    def green(s: str) -> str: return f"{_Style.GREEN}{s}{_Style.RESET}"
    @staticmethod
    def yellow(s: str) -> str: return f"{_Style.YELLOW}{s}{_Style.RESET}"
    @staticmethod
    def red(s: str) -> str: return f"{_Style.RED}{s}{_Style.RESET}"
    @staticmethod
    def dim(s: str) -> str: return f"{_Style.DIM}{s}{_Style.RESET}"
    @staticmethod
    def bold(s: str) -> str: return f"{_Style.BOLD}{s}{_Style.RESET}"


# ============================================================
# 异步 input：input() 默认阻塞事件循环，要包到线程里
# ============================================================
async def _ainput(prompt: str = "") -> str:
    return await asyncio.to_thread(input, prompt)


# ============================================================
# 单轮对话
# ============================================================
async def _run_turn(
    graph,
    user_input: str,
    thread_id: str,
    turn_number: int,
) -> None:
    """跑一轮对话：M8 token 级流式输出 + 节点切换提示。"""
    run_config = make_thread_config(thread_id)
    start_t = time.time()
    first_token_t: float | None = None

    if turn_number == 1:
        state = create_initial_state(user_input, thread_id=thread_id, turn=1)
    else:
        state = {"messages": [HumanMessage(content=user_input)],
                 "turn_number": turn_number}

    last_node_printed = ""
    answer_started = False

    try:
        # 用 M8 stream_graph 拿到归一化的 (event_type, payload) 流
        async for ev_type, payload in stream_graph(graph, state, run_config):
            if ev_type == "node":
                node_name = payload
                if node_name != last_node_printed:
                    last_node_printed = node_name
                    print(_Style.dim(f"  · [{node_name}]"))

            elif ev_type == "token":
                if not answer_started:
                    # 第一个 token：先打印答案标题
                    print()
                    print(_Style.bold(_Style.green("══════ 答案 ══════")))
                    answer_started = True
                    first_token_t = time.time()
                # 真·token 级流式：直接打印不换行不缓冲
                print(payload, end="", flush=True)

            elif ev_type == "done":
                if answer_started:
                    print()  # 给最后一行加换行

        # 跑完后从 checkpointer 拿元数据
        final_state = await graph.aget_state(run_config)
        values = final_state.values

        # 若没出过 token（比如被护栏拦截走 reject 节点），降级打印 final_answer
        if not answer_started:
            print()
            print(_Style.bold(_Style.green("══════ 答案 ══════")))
            print(values.get("final_answer") or "(无答案)")

        elapsed = time.time() - start_t
        ttft = (first_token_t - start_t) if first_token_t else None
        ttft_str = f" | TTFT {ttft:.2f}s" if ttft is not None else ""

        print()
        print(_Style.dim(
            f"耗时 {elapsed:.2f}s{ttft_str} | "
            f"模型 {values.get('selected_model','-')} | "
            f"工具 {values.get('tools_needed') or []} | "
            f"重试 {values.get('retry_count', 0)} | "
            f"代码 {'✓' if values.get('execution_success') else '×'} | "
            f"重排 {'×' if values.get('rerank_skipped') else '✓'} | "
            f"摘要 {'触发' if values.get('summary_needed') else '-'}"
        ))
    except Exception as e:
        logger.exception(f"对话执行失败: {e}")
        print(_Style.red(f"❌ 出错了: {e}"))


# ============================================================
# 主循环
# ============================================================
async def amain() -> None:
    print(_Style.bold(_Style.cyan(
        "╭─────────────────────────────────────────────╮\n"
        "│    Enterprise Agent — 智能编程助手(LingYou)   │\n"
        "╰─────────────────────────────────────────────╯"
    )))

    # ---- 1. 加载配置 ----
    try:
        cfg: Config = get_config()
    except ConfigValidationError as e:
        print(_Style.red(f"❌ 配置严格校验失败:\n{e}"))
        return

    errors = cfg.validate()
    if errors:
        print(_Style.yellow("⚠️  配置警告:"))
        for err in errors:
            print(_Style.yellow(f"  · {err}"))
        if cfg.strict:
            print(_Style.red("因处于严格模式，直接退出"))
            return
        print(_Style.dim("以非严格模式继续运行（仅警告）\n"))

    # ---- 2. 启动检查点 + 编译图 ----
    print(_Style.dim(f"启动 checkpointer: {cfg.checkpoint_backend}"))

    async with create_checkpointer(cfg) as checkpointer:
        graph = compile_graph(cfg, checkpointer=checkpointer)
        thread_id = f"session-{uuid.uuid4().hex[:8]}"#利用 UUID 算法随机生成一个包含 8 位十六进制字符的极简唯一会话 ID
        print(_Style.dim(f"会话 ID: {thread_id}\n"))

        print(_Style.green(
            "提示：输入 'quit' / 'exit' 退出；输入 'new' 开新会话\n"
        ))

        turn = 0
        while True:
            try:
                user_input = (await _ainput(_Style.bold("🧑 你: "))).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue

            if user_input.lower() in {"quit", "exit", "q", "退出"}:
                print(_Style.cyan("👋 再见，LingYou希望你天天开心！"))
                break

            if user_input.lower() == "new":
                thread_id = f"session-{uuid.uuid4().hex[:8]}"
                turn = 0
                print(_Style.cyan(f"🆕 新会话: {thread_id}\n"))
                continue

            turn += 1
            print(_Style.dim(f"--- Turn {turn} ---"))
            await _run_turn(graph, user_input, thread_id, turn)
            print()


def main() -> None:
    """同步入口，用asyncio.run 驱动 amain。"""
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
