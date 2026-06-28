"""
================================================================
test_questions.py — 30 道编程黄金测试集
================================================================

数据组织：
- 10 道简单编程（singel-function）→ 期望 router 选 simple
- 10 道搜索+编程（search + code）→ 期望同时调用 search 和 code 工具
- 10 道复杂分析（complex reasoning）→ 期望 router 选 complex

每道题包含:
    - id:               唯一 ID
    - category:         分类
    - question:         喂给 Agent 的用户输入
    - expected_tools:   预期 Agent 应调用的工具集（用于工具命中率指标）
    - expected_complexity: 预期复杂度分类（用于路由准确率指标）
    - rubric:           （可选）人工评分要点

为什么不需要 ground_truth_answer:
    Ragas 的 Faithfulness 评估的是"答案是否忠于上下文"，
    不需要参考答案；Answer Relevance 评估的是"答案是否回答了问题"，
    也不需要参考答案。这两个指标完全 reference-free，更适合编程场景。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GoldenQuestion:
    """单道黄金测试题。"""
    id: str
    category: str               # "simple" | "search_code" | "complex"
    question: str
    expected_tools: tuple[str, ...] = ()
    expected_complexity: str = "simple"
    rubric: str = ""            # 人工评分要点（可空）


# ============================================================
# 第一组：10 道简单编程
# ============================================================
SIMPLE_CODING_QUESTIONS: tuple[GoldenQuestion, ...] = (
    GoldenQuestion(
        id="simple_01",
        category="simple",
        question="写一个 Python 函数计算斐波那契数列第 n 项，n=10 时输出结果。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="函数正确，n=10 输出 55，代码能跑通。",
    ),
    GoldenQuestion(
        id="simple_02",
        category="simple",
        question="实现一个二分查找，并测试在 [1,3,5,7,9,11] 中找到 7 的索引。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="返回索引 3，代码运行成功。",
    ),
    GoldenQuestion(
        id="simple_03",
        category="simple",
        question="用 Python 反转字符串 'enterprise_agent'，输出反转结果。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="输出 'tnega_esirpretne'。",
    ),
    GoldenQuestion(
        id="simple_04",
        category="simple",
        question="写一个判断字符串是否是回文的函数，并测试 'level' 和 'python'。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="'level'->True，'python'->False。",
    ),
    GoldenQuestion(
        id="simple_05",
        category="simple",
        question="计算 1 到 100 所有偶数之和，用 Python 实现并打印。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="结果应为 2550。",
    ),
    GoldenQuestion(
        id="simple_06",
        category="simple",
        question="实现冒泡排序，并对 [5,2,8,1,9,3] 排序后打印。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="输出 [1,2,3,5,8,9]。",
    ),
    GoldenQuestion(
        id="simple_07",
        category="simple",
        question="用 Python 把 [1,2,3,4,5,6] 拆成奇数列表和偶数列表并打印。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="奇数 [1,3,5]，偶数 [2,4,6]。",
    ),
    GoldenQuestion(
        id="simple_08",
        category="simple",
        question="写一个函数计算列表 [3.5, 1.2, 7.8, 2.4, 5.6] 的平均值和方差。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="平均值 4.1，方差正确。",
    ),
    GoldenQuestion(
        id="simple_09",
        category="simple",
        question="实现一个简单的 Caesar 加密函数（移位 3），加密 'hello' 并打印。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="输出 'khoor'。",
    ),
    GoldenQuestion(
        id="simple_10",
        category="simple",
        question="用 Python 计算 25 的平方根并保留 4 位小数。",
        expected_tools=("code",),
        expected_complexity="simple",
        rubric="输出 5.0000。",
    ),
)


# ============================================================
# 第二组：10 道搜索 + 编程混合
# ============================================================
SEARCH_AND_CODE_QUESTIONS: tuple[GoldenQuestion, ...] = (
    GoldenQuestion(
        id="search_code_01",
        category="search_code",
        question="查一下 Python 3.12 的新特性，然后写一段代码演示其中一个新特性。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="搜索结果相关，代码示例能运行。",
    ),
    GoldenQuestion(
        id="search_code_02",
        category="search_code",
        question="查一下 FastAPI 的依赖注入用法，并写一个最小可运行的示例。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="代码包含 Depends，能逻辑运行。",
    ),
    GoldenQuestion(
        id="search_code_03",
        category="search_code",
        question="搜索 numpy 数组的 broadcasting 规则，并用一段代码演示。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="代码演示了广播规则。",
    ),
    GoldenQuestion(
        id="search_code_04",
        category="search_code",
        question="查一下 Python 装饰器的最佳实践，并实现一个带参数的计时装饰器。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="装饰器接收参数，正确测时。",
    ),
    GoldenQuestion(
        id="search_code_05",
        category="search_code",
        question="搜索 asyncio.gather 和 asyncio.wait 的区别，并用代码演示。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="演示两者输出差异。",
    ),
    GoldenQuestion(
        id="search_code_06",
        category="search_code",
        question="查一下 pytest 的 fixture 作用域，并写一个 session 级 fixture 的例子。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="fixture 标记 scope='session'。",
    ),
    GoldenQuestion(
        id="search_code_07",
        category="search_code",
        question="搜索 dataclasses 和 pydantic BaseModel 的差异，写一段代码同时定义两者并对比序列化。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="代码同时给出两种实现。",
    ),
    GoldenQuestion(
        id="search_code_08",
        category="search_code",
        question="查一下 Python 的 contextlib.contextmanager 用法，写一个临时切换工作目录的上下文管理器。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="正确 yield 并恢复目录。",
    ),
    GoldenQuestion(
        id="search_code_09",
        category="search_code",
        question="搜索 Python 中 LRU 缓存的实现方法，并用 functools.lru_cache 写一个带最大容量的斐波那契函数。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="使用 @lru_cache(maxsize=...)，输出正确。",
    ),
    GoldenQuestion(
        id="search_code_10",
        category="search_code",
        question="查一下 matplotlib 画热力图的方法，画一个 5x5 随机矩阵的热力图（保存为 output.png）。",
        expected_tools=("search", "code"),
        expected_complexity="simple",
        rubric="代码使用 imshow 或 heatmap，生成 output.png。",
    ),
)


# ============================================================
# 第三组：10 道复杂分析（应路由到 gpt-4o）
# ============================================================
COMPLEX_QUESTIONS: tuple[GoldenQuestion, ...] = (
    GoldenQuestion(
        id="complex_01",
        category="complex",
        question="设计一个分布式任务队列系统，对比 Celery、RQ、Dramatiq 的优劣，并给出选型建议。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="覆盖至少三个维度的对比，给出明确推荐。",
    ),
    GoldenQuestion(
        id="complex_02",
        category="complex",
        question="分析 Python GIL 的影响，并写代码对比 CPU 密集型任务在多线程 vs 多进程下的耗时。",
        expected_tools=("search", "code"),
        expected_complexity="complex",
        rubric="代码同时跑两种方式，并解释结果差异。",
    ),
    GoldenQuestion(
        id="complex_03",
        category="complex",
        question="为一个高并发 API 服务设计缓存策略，对比 Redis、Memcached、本地内存缓存的取舍。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="给出多层级缓存设计，包含失效策略。",
    ),
    GoldenQuestion(
        id="complex_04",
        category="complex",
        question="重构这段代码使其更 Pythonic 且性能更好：\n```python\nresult = []\nfor i in range(10000):\n    if i % 2 == 0:\n        result.append(i * i)\n```\n并解释每个改动。",
        expected_tools=("code",),
        expected_complexity="complex",
        rubric="使用列表推导式或 numpy，并解释改动。",
    ),
    GoldenQuestion(
        id="complex_05",
        category="complex",
        question="设计一个支持 OAuth2 的微服务认证模块，列出关键组件、接口、数据流。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="覆盖 token 颁发、验证、刷新流程。",
    ),
    GoldenQuestion(
        id="complex_06",
        category="complex",
        question="分析 LangGraph 的 checkpointer 机制，对比 SqliteSaver 和 PostgresSaver 在生产环境的取舍。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="覆盖并发、容量、运维三个角度。",
    ),
    GoldenQuestion(
        id="complex_07",
        category="complex",
        question="一个 Python Web 服务出现内存泄漏，请给出排查思路（含工具）和典型的根因清单。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="覆盖 tracemalloc / objgraph / memory_profiler 等工具。",
    ),
    GoldenQuestion(
        id="complex_08",
        category="complex",
        question="给定一份销售数据 CSV（销售员、地区、销售额、日期），用 RFM 模型做客户分层并写完整代码。",
        expected_tools=("search", "code"),
        expected_complexity="complex",
        rubric="代码包含 R / F / M 三维度计算和分层。",
    ),
    GoldenQuestion(
        id="complex_09",
        category="complex",
        question="设计一个文件上传 + 病毒扫描 + 异步入库的工作流，给出架构图描述和关键代码骨架。",
        expected_tools=("search", "code"),
        expected_complexity="complex",
        rubric="包含病毒扫描调用、异步任务编排。",
    ),
    GoldenQuestion(
        id="complex_10",
        category="complex",
        question="对比 React Server Components、Vue 3 Suspense、Solid Resources 在数据获取层的设计哲学差异。",
        expected_tools=("search",),
        expected_complexity="complex",
        rubric="覆盖三种框架，对比异步数据流。",
    ),
)


# ============================================================
# 全部 30 道
# ============================================================
ALL_QUESTIONS: tuple[GoldenQuestion, ...] = (
    *SIMPLE_CODING_QUESTIONS,
    *SEARCH_AND_CODE_QUESTIONS,
    *COMPLEX_QUESTIONS,
)


def get_questions(
    *,
    category: str | None = None,
    limit: int | None = None,
) -> list[GoldenQuestion]:
    """
    取黄金测试集，可按类别筛选。

    Args:
        category: "simple" | "search_code" | "complex" | None（全部）
        limit:    最多返回多少道（用于 quick 模式）

    Returns:
        list[GoldenQuestion]
    """
    if category is None:
        result = list(ALL_QUESTIONS)
    else:
        result = [q for q in ALL_QUESTIONS if q.category == category]
    if limit is not None:
        result = result[:limit]
    return result


__all__ = [
    "GoldenQuestion",
    "ALL_QUESTIONS",
    "SIMPLE_CODING_QUESTIONS",
    "SEARCH_AND_CODE_QUESTIONS",
    "COMPLEX_QUESTIONS",
    "get_questions",
]
