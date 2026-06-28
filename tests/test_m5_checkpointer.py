"""
================================================================
test_m5_checkpointer.py
================================================================

Module 5（持久化检查点）的单元测试。

覆盖范围:
1. SQLite 后端的 create_checkpointer 能正常创建/关闭
2. 写入状态 → 读取状态 → 数据一致
3. 不同 thread_id 之间隔离
4. 跨会话持久化（关闭后重开仍能读到旧数据）
5. health_check 在健康连接上返回 True
6. list_threads 能枚举出已写入的 thread
7. clear_thread 能清空指定线程
8. make_thread_config 格式正确
9. 未知 backend 抛 ValueError
10. Postgres 路径在缺依赖时抛清晰的 ImportError

运行:
    pytest tests/test_m5_checkpointer.py -v
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from enterprise_agent.config import Config, ModelSpec
from enterprise_agent.modules.m5_checkpointer import (
    clear_thread,
    create_checkpointer,
    health_check,
    list_threads,
    make_thread_config,
)


# ============================================================
# 共享的迷你 State Schema（用于测试图）
# 必须定义在模块顶层，否则 LangGraph 的 get_type_hints 解析不到 Annotated
# ============================================================
class MiniMessageState(TypedDict):
    """带消息追加的最小状态。"""
    messages: Annotated[list, add_messages]
    counter: int


class MiniValueState(TypedDict):
    """单值最小状态。"""
    value: str


class MiniIntState(TypedDict):
    """单整数状态。"""
    x: int


# ============================================================
# Fixtures
# ============================================================
@pytest.fixture
def tmp_sqlite_config(tmp_path: Path) -> Config:
    """
    构造一个使用临时 SQLite 文件的 Config。
    每个测试用例独立，避免互相污染。
    """
    cfg = Config()
    cfg.checkpoint_backend = "sqlite"
    cfg.sqlite_db_path = str(tmp_path / "test_checkpoints.db")
    return cfg


# ============================================================
# 1. 工厂函数基础行为
# ============================================================
class TestCheckpointerFactory:
    """create_checkpointer 的基础 API 测试。"""

    @pytest.mark.asyncio
    async def test_sqlite_checkpointer_creates_and_closes(self, tmp_sqlite_config):
        """SQLite 检查点应能成功创建并退出 context."""
        async with create_checkpointer(tmp_sqlite_config) as cp:
            assert cp is not None
            # 应有标准的异步方法
            assert hasattr(cp, "aput")
            assert hasattr(cp, "aget")
            assert hasattr(cp, "alist")

    @pytest.mark.asyncio
    async def test_sqlite_creates_db_file(self, tmp_sqlite_config):
        """SQLite 应在指定路径创建数据库文件。"""
        db_path = Path(tmp_sqlite_config.sqlite_db_path)
        assert not db_path.exists()  # 初始不存在

        async with create_checkpointer(tmp_sqlite_config) as cp:
            # setup 应已建表
            assert db_path.exists()

    @pytest.mark.asyncio
    async def test_unknown_backend_raises_value_error(self, tmp_sqlite_config):
        """未知后端必须抛 ValueError。"""
        tmp_sqlite_config.checkpoint_backend = "redis"  # 不支持
        with pytest.raises(ValueError, match="未知的检查点后端"):
            async with create_checkpointer(tmp_sqlite_config) as _:
                pass

    @pytest.mark.asyncio
    async def test_relative_path_resolves_to_project_root(self, tmp_path):
        """相对路径应基于 project_root 解析。"""
        cfg = Config()
        cfg.checkpoint_backend = "sqlite"
        cfg.sqlite_db_path = "data/test_relative.db"  # 相对路径
        cfg.project_root = tmp_path  # 把 root 改到临时目录
        # 确保 data 目录存在
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)

        async with create_checkpointer(cfg) as _:
            expected = tmp_path / "data" / "test_relative.db"
            assert expected.exists(), f"期望文件 {expected} 应该被创建"


# ============================================================
# 2. 状态持久化与读取
# ============================================================
class TestPersistence:
    """验证检查点真正能存/取状态。"""

    @pytest.mark.asyncio
    async def test_write_and_read_state(self, tmp_sqlite_config):
        """
        通过最小图验证：
            1. ainvoke 一次后状态被写入
            2. aget_tuple 能读出来
        """
        async def increment_node(state: MiniMessageState) -> dict:
            return {"counter": state.get("counter", 0) + 1}

        builder = StateGraph(MiniMessageState)
        builder.add_node("inc", increment_node)
        builder.add_edge(START, "inc")
        builder.add_edge("inc", END)

        async with create_checkpointer(tmp_sqlite_config) as cp:
            graph = builder.compile(checkpointer=cp)
            cfg = make_thread_config("test-thread-1")

            # 跑一次
            await graph.ainvoke({"counter": 0, "messages": []}, config=cfg)

            # 直接从 checkpointer 读取
            tup = await cp.aget_tuple(cfg)
            assert tup is not None
            assert tup.checkpoint["channel_values"]["counter"] == 1

    @pytest.mark.asyncio
    async def test_thread_isolation(self, tmp_sqlite_config):
        """不同 thread_id 必须隔离。"""
        async def write_node(state: MiniValueState) -> dict:
            return {"value": state.get("value", "")}

        builder = StateGraph(MiniValueState)
        builder.add_node("w", write_node)
        builder.add_edge(START, "w")
        builder.add_edge("w", END)

        async with create_checkpointer(tmp_sqlite_config) as cp:
            graph = builder.compile(checkpointer=cp)

            await graph.ainvoke({"value": "alpha"}, config=make_thread_config("t-A"))
            await graph.ainvoke({"value": "beta"}, config=make_thread_config("t-B"))

            tup_a = await cp.aget_tuple(make_thread_config("t-A"))
            tup_b = await cp.aget_tuple(make_thread_config("t-B"))

            assert tup_a.checkpoint["channel_values"]["value"] == "alpha"
            assert tup_b.checkpoint["channel_values"]["value"] == "beta"

    @pytest.mark.asyncio
    async def test_persistence_across_sessions(self, tmp_sqlite_config):
        """
        关键测试：关闭检查点后重新打开，旧数据仍能读到。
        这是"持久化"区别于"内存"的本质。
        """
        async def w(state: MiniValueState) -> dict:
            return {"value": state.get("value", "")}

        builder = StateGraph(MiniValueState)
        builder.add_node("w", w)
        builder.add_edge(START, "w")
        builder.add_edge("w", END)

        cfg = make_thread_config("persistent-session")

        # ---- 第一次会话：写入数据 ----
        async with create_checkpointer(tmp_sqlite_config) as cp:
            graph = builder.compile(checkpointer=cp)
            await graph.ainvoke({"value": "should_persist"}, config=cfg)

        # ---- 完全退出后，第二次会话：能读到 ----
        async with create_checkpointer(tmp_sqlite_config) as cp2:
            tup = await cp2.aget_tuple(cfg)
            assert tup is not None, "持久化失败：重新打开后读不到旧数据"
            assert tup.checkpoint["channel_values"]["value"] == "should_persist"


# ============================================================
# 3. 运维辅助函数
# ============================================================
class TestMaintenance:
    """health_check / list_threads / clear_thread。"""

    @pytest.mark.asyncio
    async def test_health_check_on_fresh_db(self, tmp_sqlite_config):
        """新建数据库应通过健康检查。"""
        async with create_checkpointer(tmp_sqlite_config) as cp:
            assert await health_check(cp) is True

    @pytest.mark.asyncio
    async def test_list_threads_empty(self, tmp_sqlite_config):
        """空数据库应返回空列表。"""
        async with create_checkpointer(tmp_sqlite_config) as cp:
            threads = await list_threads(cp)
            assert isinstance(threads, list)
            assert len(threads) == 0

    @pytest.mark.asyncio
    async def test_list_threads_after_writes(self, tmp_sqlite_config):
        """写入后应能枚举到 thread_id。"""
        async def n(state: MiniIntState) -> dict:
            return {"x": 1}

        builder = StateGraph(MiniIntState)
        builder.add_node("n", n)
        builder.add_edge(START, "n")
        builder.add_edge("n", END)

        async with create_checkpointer(tmp_sqlite_config) as cp:
            g = builder.compile(checkpointer=cp)
            await g.ainvoke({"x": 0}, config=make_thread_config("alpha"))
            await g.ainvoke({"x": 0}, config=make_thread_config("beta"))

            threads = await list_threads(cp)
            assert "alpha" in threads
            assert "beta" in threads

    @pytest.mark.asyncio
    async def test_clear_thread_removes_data(self, tmp_sqlite_config):
        """clear_thread 后该 thread 应不可读。"""
        async def n(state: MiniIntState) -> dict:
            return {"x": 42}

        builder = StateGraph(MiniIntState)
        builder.add_node("n", n)
        builder.add_edge(START, "n")
        builder.add_edge("n", END)

        cfg = make_thread_config("doomed-thread")
        async with create_checkpointer(tmp_sqlite_config) as cp:
            g = builder.compile(checkpointer=cp)
            await g.ainvoke({"x": 0}, config=cfg)

            # 确认存在
            tup = await cp.aget_tuple(cfg)
            assert tup is not None

            # 清除
            await clear_thread(cp, "doomed-thread")

            # 应已不存在
            tup_after = await cp.aget_tuple(cfg)
            assert tup_after is None


# ============================================================
# 4. make_thread_config
# ============================================================
class TestMakeThreadConfig:
    def test_basic_format(self):
        cfg = make_thread_config("xyz")
        assert cfg == {"configurable": {"thread_id": "xyz"}}

    def test_with_extras(self):
        cfg = make_thread_config("abc", user_id="u-1", trace=True)
        assert cfg["configurable"]["thread_id"] == "abc"
        assert cfg["configurable"]["user_id"] == "u-1"
        assert cfg["configurable"]["trace"] is True


# ============================================================
# 5. Postgres 路径（条件性测试）
# ============================================================
class TestPostgresBackend:
    """
    Postgres 测试：仅当依赖已安装且 PG 可用时才跑。
    否则验证错误信息友好。
    """

    @pytest.mark.asyncio
    async def test_postgres_path_clear_error_when_not_installed(self):
        """没装 langgraph-checkpoint-postgres 时应给出清晰提示。"""
        cfg = Config()
        cfg.checkpoint_backend = "postgres"
        cfg.pg_config = {
            "host": "127.0.0.1", "port": 5432,
            "dbname": "x", "user": "y", "password": "z",
        }

        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # noqa: F401
            pytest.skip("Postgres 已安装，跳过 ImportError 验证")
        except ImportError:
            pass

        # 没装时，应抛 ImportError 且消息友好
        with pytest.raises(ImportError, match="psycopg"):
            async with create_checkpointer(cfg) as _:
                pass


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
