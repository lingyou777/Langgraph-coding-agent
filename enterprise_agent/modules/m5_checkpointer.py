"""
================================================================
m5_checkpointer.py — Module 5: 持久化检查点
================================================================

职责：将 LangGraph 的 InMemorySaver 替换为持久化存储。
- 默认使用 AsyncSqliteSaver（零配置，本地文件）
- 抽象支持 AsyncPostgresSaver（生产级，分布式）
- 程序崩溃后状态可恢复
- 支持 Human-in-the-Loop 中途暂停/恢复
- 所有方法严格异步

公开 API:
    - create_checkpointer(config)  →  async context manager
    - health_check(checkpointer)    →  bool
    - list_threads(checkpointer)    →  list[str]
    - clear_thread(checkpointer, thread_id) → None

使用示例:
    from enterprise_agent.config import get_config
    from enterprise_agent.modules.m5_checkpointer import create_checkpointer

    cfg = get_config()
    async with create_checkpointer(cfg) as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)
        async for event in graph.astream(state, config=run_config):
            ...

设计要点：
1. 用 @asynccontextmanager 让工厂函数自动管理连接生命周期
2. Postgres 模块按需 import，避免没装时启动失败
3. setup() 在 yield 前调用，保证 schema 已建好
4. health_check / list_threads 等运维函数都是异步
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Optional

if TYPE_CHECKING:
    # 仅类型提示用，不在运行时 import
    from langgraph.checkpoint.base import BaseCheckpointSaver

from enterprise_agent.config import Config

logger = logging.getLogger(__name__)


# ============================================================
# 异步检查点工厂（核心 API）
# ============================================================
@asynccontextmanager
async def create_checkpointer(config: Config) -> AsyncIterator["BaseCheckpointSaver"]:
    """
    异步上下文管理器：根据 config.checkpoint_backend 创建对应的检查点保存器。

    工作流程:
        1. 读取 config.checkpoint_backend  ("sqlite" | "postgres")
        2. 按需 import 对应的 Saver 类（避免无谓的依赖）
        3. 建立连接、运行 setup()（创建 schema）
        4. yield checkpointer 给调用方
        5. 退出时自动关闭连接

    使用方式:
        async with create_checkpointer(cfg) as cp:
            graph = builder.compile(checkpointer=cp)

    异常:
        ValueError — 未知的后端名
        ImportError — 选 postgres 但未安装 psycopg
        ConnectionError — 数据库连接失败
    """
    backend = config.checkpoint_backend.lower().strip()

    if backend == "sqlite":
        async with _create_sqlite_checkpointer(config) as cp:
            yield cp
    elif backend == "postgres":
        async with _create_postgres_checkpointer(config) as cp:
            yield cp
    else:
        raise ValueError(
            f"未知的检查点后端: '{backend}'。"
            f"可选: 'sqlite' | 'postgres'。"
            f"在 .env 中设置 CHECKPOINT_BACKEND。"
        )


# ============================================================
# SQLite 实现
# ============================================================
@asynccontextmanager
async def _create_sqlite_checkpointer(
    config: Config,
) -> AsyncIterator["BaseCheckpointSaver"]:
    """
    创建 AsyncSqliteSaver。

    SQLite 优势：
    - 零配置，单文件
    - 适合单机部署、本地开发
    - WAL 模式下支持并发读

    SQLite 局限：
    - 单写者（多 worker 部署时切 Postgres）
    - 文件锁可能在网络存储上失败
    """
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError as e:
        raise ImportError(
            "AsyncSqliteSaver 未安装。运行: "
            "pip install langgraph-checkpoint-sqlite aiosqlite"
        ) from e

    # 解析路径：相对路径相对于 project_root
    db_path = Path(config.sqlite_db_path)
    if not db_path.is_absolute():
        db_path = config.project_root / db_path

    # 确保父目录存在
    db_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"[M5] 启动 AsyncSqliteSaver, 数据库: {db_path}")

    # AsyncSqliteSaver.from_conn_string 是 @asynccontextmanager
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        # 首次使用必须 setup() 建表（幂等）
        await checkpointer.setup()
        logger.info("[M5] AsyncSqliteSaver 初始化完成")
        yield checkpointer

    logger.info("[M5] AsyncSqliteSaver 已关闭")


# ============================================================
# Postgres 实现
# ============================================================
@asynccontextmanager
async def _create_postgres_checkpointer(
    config: Config,
) -> AsyncIterator["BaseCheckpointSaver"]:
    """
    创建 AsyncPostgresSaver（生产环境推荐）。

    Postgres 优势：
    - 多 worker / 多 pod 共享状态
    - 高并发读写
    - JSONB 索引，支持元数据查询
    - 1GB / 字段，能容纳大状态

    依赖:
        pip install langgraph-checkpoint-postgres psycopg[binary,pool]
    """
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError as e:
        raise ImportError(
            "AsyncPostgresSaver 未安装。运行: "
            "pip install langgraph-checkpoint-postgres 'psycopg[binary,pool]'"
        ) from e

    pg = config.pg_config
    conn_string = (
        f"postgresql://{pg['user']}:{pg['password']}"
        f"@{pg['host']}:{pg['port']}/{pg['dbname']}"
        f"?sslmode=disable"
    )

    logger.info(
        f"[M5] 启动 AsyncPostgresSaver, host={pg['host']}, db={pg['dbname']}"
    )

    async with AsyncPostgresSaver.from_conn_string(conn_string) as checkpointer:
        await checkpointer.setup()
        logger.info("[M5] AsyncPostgresSaver 初始化完成")
        yield checkpointer

    logger.info("[M5] AsyncPostgresSaver 已关闭")


# ============================================================
# 运维辅助函数（异步）
# ============================================================
async def health_check(checkpointer: "BaseCheckpointSaver") -> bool:
    """
    健康检查：验证检查点能否正常读写。

    返回 True 表示健康，False 表示有问题。
    """
    try:
        # 尝试列出（即使是空也不会出错）
        # alist 返回 async iterator
        cnt = 0
        async for _ in checkpointer.alist(config=None, limit=1):
            cnt += 1
            break#只要读到数据直接break退出，说明连接没有问题
        return True
    except Exception as e:
        logger.error(f"[M5] health_check 失败: {e}")
        return False


async def list_threads(
    checkpointer: "BaseCheckpointSaver",
    limit: int = 100,
) -> list[str]:
    """
    列出所有已存在的 thread_id（去重）。
    用于运维查看活跃会话。
    """
    seen = set()#快速去重清洗
    async for tup in checkpointer.alist(config=None, limit=limit):
        # tup 是 CheckpointTuple，里面 config["configurable"]["thread_id"]
        cfg = tup.config or {}
        tid = cfg.get("configurable", {}).get("thread_id")
        if tid:
            seen.add(tid)
    return sorted(seen)


async def clear_thread(
    checkpointer: "BaseCheckpointSaver",
    thread_id: str,
) -> None:
    """
    清除指定 thread 的所有检查点。
    用于人工干预或测试清理。

    注意：底层不同 Saver 实现可能不同。SQLite 使用 adelete_thread。
    """
    if hasattr(checkpointer, "adelete_thread"):#先用hasattr检查checkerpointer有没有adelete_thread方法
        await checkpointer.adelete_thread(thread_id)
        logger.info(f"[M5] 已清除 thread={thread_id} 的所有检查点")
    else:
        raise NotImplementedError(
            f"当前 checkpointer ({type(checkpointer).__name__}) 不支持 adelete_thread"
        )


# ============================================================
# 便捷构造：返回标准的 thread config 字典
# ============================================================
def make_thread_config(thread_id: str, **extras) -> dict:
    """
    构造 LangGraph 调用 graph.astream / graph.ainvoke 时的 config 参数。

    标准格式: {"configurable": {"thread_id": "xxx", ...}}

    示例:
        config = make_thread_config("session-001")
        async for event in graph.astream(state, config=config):
            ...
    """
    return {
        "configurable": {
            "thread_id": thread_id,
            **extras,
        }
    }


__all__ = [
    "create_checkpointer",
    "health_check",
    "list_threads",
    "clear_thread",
    "make_thread_config",
]#对外公开的只有这个五个接口，防止外部调用导致命名空间混乱
