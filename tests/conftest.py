"""
pytest 配置：注册 asyncio 模式 + 项目路径
"""
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


def pytest_collection_modifyitems(config, items):
    """自动给所有 async 测试加上 asyncio 标记。"""
    for item in items:
        if "asyncio" in item.keywords:
            continue
        if hasattr(item, "function"):
            import asyncio
            if asyncio.iscoroutinefunction(item.function):
                item.add_marker(pytest.mark.asyncio)
