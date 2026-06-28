"""
================================================================
test_phase7_evaluation.py
================================================================

Phase 7 评测体系单测：

覆盖：
1. 黄金集结构：30 道题、ID 唯一、字段完整、分类分布
2. get_questions 筛选 / limit
3. compute_engineering_metrics 工程指标计算正确性
4. run_one_question：mock 一个最小图，确保返回的 sample 字典字段齐全
5. write_summary_csv：CSV 输出格式正确
6. plot_results：图表生成不崩

不依赖 OpenAI / Ragas API。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.evaluation.test_questions import (
    ALL_QUESTIONS,
    COMPLEX_QUESTIONS,
    GoldenQuestion,
    SEARCH_AND_CODE_QUESTIONS,
    SIMPLE_CODING_QUESTIONS,
    get_questions,
)
from enterprise_agent.evaluation.ragas_eval import (
    compute_engineering_metrics,
    plot_results,
    run_one_question,
    write_summary_csv,
)


# ============================================================
# 1. 黄金集结构
# ============================================================
class TestGoldenQuestions:
    def test_total_count_is_30(self):
        assert len(ALL_QUESTIONS) == 30

    def test_three_groups_balanced(self):
        assert len(SIMPLE_CODING_QUESTIONS) == 10
        assert len(SEARCH_AND_CODE_QUESTIONS) == 10
        assert len(COMPLEX_QUESTIONS) == 10

    def test_all_ids_unique(self):
        ids = [q.id for q in ALL_QUESTIONS]
        assert len(ids) == len(set(ids))

    def test_all_questions_have_required_fields(self):
        for q in ALL_QUESTIONS:
            assert isinstance(q, GoldenQuestion)
            assert q.id and isinstance(q.id, str)
            assert q.question and isinstance(q.question, str)
            assert q.category in {"simple", "search_code", "complex"}
            assert q.expected_complexity in {"simple", "complex"}
            assert isinstance(q.expected_tools, tuple)

    def test_simple_questions_only_use_code(self):
        """simple 组应只调用 code 工具。"""
        for q in SIMPLE_CODING_QUESTIONS:
            assert "code" in q.expected_tools
            assert "search" not in q.expected_tools

    def test_search_code_questions_use_both(self):
        """search_code 组必须同时含搜索和代码。"""
        for q in SEARCH_AND_CODE_QUESTIONS:
            assert "search" in q.expected_tools
            assert "code" in q.expected_tools

    def test_complex_questions_marked_complex(self):
        for q in COMPLEX_QUESTIONS:
            assert q.expected_complexity == "complex"


# ============================================================
# 2. get_questions
# ============================================================
class TestGetQuestions:
    def test_no_filter_returns_all(self):
        assert len(get_questions()) == 30

    def test_filter_by_category(self):
        simple = get_questions(category="simple")
        assert len(simple) == 10
        assert all(q.category == "simple" for q in simple)

    def test_limit(self):
        assert len(get_questions(limit=5)) == 5
        assert len(get_questions(category="complex", limit=3)) == 3


# ============================================================
# 3. 工程指标计算
# ============================================================
class TestEngineeringMetrics:
    def test_perfect_route_accuracy(self):
        samples = [
            {"complexity": "simple", "expected_complexity": "simple",
             "tools_used": ["code"], "expected_tools": ["code"],
             "execution_success": True, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
            {"complexity": "complex", "expected_complexity": "complex",
             "tools_used": ["search"], "expected_tools": ["search"],
             "execution_success": False, "retry_count": 0,
             "elapsed_s": 2.0, "error": None},
        ]
        m = compute_engineering_metrics(samples)
        assert m["route_accuracy"] == 1.0
        assert m["tools_jaccard_mean"] == 1.0
        assert m["error_rate"] == 0.0

    def test_partial_route_accuracy(self):
        samples = [
            {"complexity": "simple", "expected_complexity": "simple",
             "tools_used": [], "expected_tools": [],
             "execution_success": False, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
            {"complexity": "simple", "expected_complexity": "complex",  # 路由错误
             "tools_used": [], "expected_tools": [],
             "execution_success": False, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
        ]
        m = compute_engineering_metrics(samples)
        assert m["route_accuracy"] == 0.5

    def test_jaccard_partial_overlap(self):
        samples = [
            {"complexity": "simple", "expected_complexity": "simple",
             "tools_used": ["code"],
             "expected_tools": ["code", "search"],  # Jaccard = 1/2
             "execution_success": True, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
        ]
        m = compute_engineering_metrics(samples)
        assert m["tools_jaccard_mean"] == 0.5

    def test_code_success_rate(self):
        samples = [
            {"complexity": "simple", "expected_complexity": "simple",
             "tools_used": ["code"], "expected_tools": ["code"],
             "execution_success": True, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
            {"complexity": "simple", "expected_complexity": "simple",
             "tools_used": ["code"], "expected_tools": ["code"],
             "execution_success": False, "retry_count": 1,
             "elapsed_s": 1.0, "error": None},
        ]
        m = compute_engineering_metrics(samples)
        assert m["code_success_rate"] == 0.5

    def test_error_rate(self):
        samples = [
            {"complexity": "x", "expected_complexity": "x",
             "tools_used": [], "expected_tools": [],
             "execution_success": False, "retry_count": 0,
             "elapsed_s": 1.0, "error": "boom"},
            {"complexity": "x", "expected_complexity": "x",
             "tools_used": [], "expected_tools": [],
             "execution_success": True, "retry_count": 0,
             "elapsed_s": 1.0, "error": None},
        ]
        m = compute_engineering_metrics(samples)
        assert m["error_rate"] == 0.5


# ============================================================
# 4. run_one_question (mock graph)
# ============================================================
class TestRunOneQuestion:
    @pytest.mark.asyncio
    async def test_returns_complete_sample_dict(self):
        """mock graph 返回固定 state，验证 run_one_question 字段齐全。"""
        # 构造 mock graph
        graph = MagicMock()
        graph.ainvoke = AsyncMock(return_value=None)

        # mock aget_state 返回的 final state
        mock_state = MagicMock()
        mock_state.values = {
            "final_answer": "mocked answer",
            "selected_model": "gpt-4o-mini",
            "complexity": "simple",
            "tools_needed": ["code"],
            "execution_success": True,
            "retry_count": 0,
            "input_safe": True,
            "output_safe": True,
            "rerank_skipped": True,
            "generated_code": "print(1)",
            "execution_output": "1\n",
            "raw_search_documents": [],
        }
        graph.aget_state = AsyncMock(return_value=mock_state)

        q = GoldenQuestion(
            id="t1", category="simple",
            question="test",
            expected_tools=("code",),
            expected_complexity="simple",
        )
        sample = await run_one_question(graph, q)

        # 字段齐全
        for key in (
            "id", "category", "question", "answer", "contexts",
            "selected_model", "complexity", "expected_complexity",
            "tools_used", "expected_tools",
            "execution_success", "retry_count",
            "input_safe", "output_safe", "rerank_skipped",
            "elapsed_s", "error",
        ):
            assert key in sample, f"缺字段 {key}"

        assert sample["id"] == "t1"
        assert sample["answer"] == "mocked answer"
        assert sample["complexity"] == "simple"
        # contexts 应包含代码和输出
        joined = " ".join(sample["contexts"])
        assert "print(1)" in joined
        assert "1\n" in joined

    @pytest.mark.asyncio
    async def test_handles_graph_exception(self):
        """图执行抛异常时，sample 应记录 error 而非崩溃。"""
        graph = MagicMock()
        graph.ainvoke = AsyncMock(side_effect=RuntimeError("graph crashed"))
        # aget_state 仍要能返回，避免双重错
        mock_state = MagicMock()
        mock_state.values = {}
        graph.aget_state = AsyncMock(return_value=mock_state)

        q = GoldenQuestion(id="t-err", category="simple", question="x")
        sample = await run_one_question(graph, q)
        assert sample["error"] is not None
        assert "graph crashed" in sample["error"]


# ============================================================
# 5. CSV 输出
# ============================================================
class TestWriteCSV:
    def test_csv_headers_and_row(self, tmp_path):
        samples = [{
            "id": "x1", "category": "simple",
            "complexity": "simple", "expected_complexity": "simple",
            "tools_used": ["code"], "expected_tools": ["code"],
            "execution_success": True, "retry_count": 0,
            "elapsed_s": 1.5, "error": None,
        }]
        ragas_scores = {"x1": {"faithfulness": 0.9, "answer_relevancy": 0.85}}
        path = tmp_path / "summary.csv"
        write_summary_csv(samples, ragas_scores, path)

        # 验证 CSV 内容
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["id"] == "x1"
        assert rows[0]["tools_used"] == "code"
        assert float(rows[0]["faithfulness"]) == 0.9


# ============================================================
# 6. 图表生成
# ============================================================
class TestPlotResults:
    def test_chart_file_created(self, tmp_path):
        samples = [
            {"id": "q1", "category": "simple"},
            {"id": "q2", "category": "complex"},
        ]
        ragas_scores = {
            "q1": {"faithfulness": 0.8, "answer_relevancy": 0.9},
            "q2": {"faithfulness": 0.6, "answer_relevancy": 0.7},
        }
        out = tmp_path / "chart.png"
        plot_results(samples, ragas_scores, out)
        assert out.exists()
        assert out.stat().st_size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
