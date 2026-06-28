"""
================================================================
ragas_eval.py — Phase 7: Ragas 自动化评测主程序
================================================================

架构原则（严格遵守）：
1. 零侵入：本文件只 IMPORT enterprise_agent，不修改任何 Agent 代码
2. 评测器 ≠ 被评测对象：Ragas 用独立的 LLM（gpt-4o-mini）打分，
   与 Agent 内部的 LLM 调用解耦
3. 全异步：跑题用 graph.ainvoke；Ragas 评估也走异步接口
4. 健壮性：Ragas 不可用时降级到"工程指标"（路由准确率/工具命中率/耗时）

使用方式:
    cd code/chapter6/Langgraph
    # 全量评测（30 道）
    python -m enterprise_agent.evaluation.ragas_eval

    # 快速评测（前 6 道，三类各 2 道）
    python -m enterprise_agent.evaluation.ragas_eval --quick

    # 跳过 Ragas（仅工程指标）
    python -m enterprise_agent.evaluation.ragas_eval --no-ragas

输出:
    enterprise_agent/evaluation/results/
        ├── eval_<timestamp>.json    # 每道题的明细
        ├── summary_<timestamp>.csv  # 汇总表
        └── chart_<timestamp>.png    # 柱状图
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 把项目根加入 sys.path（直接 python ragas_eval.py 也能跑）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from enterprise_agent.config import Config, get_config
from enterprise_agent.graph import compile_graph
from enterprise_agent.modules.m5_checkpointer import (
    create_checkpointer,
    make_thread_config,
)
from enterprise_agent.state import create_initial_state
from enterprise_agent.evaluation.test_questions import (
    GoldenQuestion,
    SIMPLE_CODING_QUESTIONS,
    SEARCH_AND_CODE_QUESTIONS,
    COMPLEX_QUESTIONS,
    get_questions,
)


# ============================================================
# 日志
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
for noisy in ("httpx", "httpcore", "openai", "urllib3", "langchain"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("ragas_eval")


# ============================================================
# 输出目录
# ============================================================
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 单题运行
# ============================================================
async def run_one_question(
    graph,
    question: GoldenQuestion,
) -> dict[str, Any]:
    """
    跑一道题，收集所有评测需要的上下文。

    Returns:
        {
            "id", "category", "question",
            "answer", "contexts" (list[str]),
            "selected_model", "complexity",
            "tools_used", "execution_success",
            "retry_count", "input_safe", "output_safe",
            "rerank_skipped", "elapsed_s", "error" (None if ok)
        }
    """
    thread_id = f"eval-{question.id}-{uuid.uuid4().hex[:6]}"
    run_config = make_thread_config(thread_id)
    state = create_initial_state(question.question, thread_id=thread_id, turn=1)

    start_t = time.time()
    error_msg: str | None = None
    try:
        await graph.ainvoke(state, config=run_config)
    except Exception as e:
        error_msg = str(e)
        logger.error(f"[{question.id}] 运行失败: {e}")

    elapsed = time.time() - start_t

    # 从 checkpointer 拿最终 state
    try:
        final_state = await graph.aget_state(run_config)
        v = final_state.values
    except Exception as e:
        v = {}
        error_msg = error_msg or f"读取最终状态失败: {e}"

    # 拼出 Ragas 需要的 contexts（搜索文档 + 代码 + 执行输出）
    contexts: list[str] = []
    for d in (v.get("reranked_documents") or v.get("raw_search_documents") or []):
        title = d.get("title", "")
        content = d.get("content", "")
        if content:
            contexts.append(f"[{title}] {content}".strip())
    if v.get("generated_code"):
        contexts.append(f"[Generated Code]\n{v['generated_code']}")
    if v.get("execution_output"):
        contexts.append(f"[Execution Output]\n{v['execution_output']}")
    if not contexts:
        # Ragas 要求至少 1 条 context
        contexts = ["(no context)"]

    return {
        "id": question.id,
        "category": question.category,
        "question": question.question,
        "answer": v.get("final_answer", "(no answer)"),
        "contexts": contexts,
        # 工程指标
        "selected_model": v.get("selected_model", ""),
        "complexity": v.get("complexity", ""),
        "expected_complexity": question.expected_complexity,
        "tools_used": list(v.get("tools_needed") or []),
        "expected_tools": list(question.expected_tools),
        "execution_success": bool(v.get("execution_success", False)),
        "retry_count": int(v.get("retry_count", 0)),
        "input_safe": bool(v.get("input_safe", True)),
        "output_safe": bool(v.get("output_safe", True)),
        "rerank_skipped": bool(v.get("rerank_skipped", True)),
        "elapsed_s": round(elapsed, 3),
        "error": error_msg,
    }


# ============================================================
# Ragas 评分
# ============================================================
async def run_ragas_scoring(
    samples: list[dict[str, Any]],
    cfg: Config,
) -> dict[str, dict[str, float]]:
    """
    用 Ragas 给每道题打分，返回 {question_id: {metric: score}}。

    指标:
        - faithfulness: 答案是否忠于上下文（防幻觉）
        - answer_relevancy: 答案是否真的回答了问题

    失败时返回空 dict（评测降级，不影响工程指标）。
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        logger.warning(f"Ragas 未安装或不可用，跳过语义评分: {e}")
        return {}

    # 评测器使用独立 LLM 实例，与 Agent 内部 LLM 解耦
    spec = cfg.model_registry["gpt-4o-mini"]
    evaluator_llm = ChatOpenAI(
        model=spec.name,
        api_key=spec.api_key,
        base_url=spec.base_url,
        temperature=0.0,
        timeout=60.0,
    )

    # 构造 Ragas Dataset
    rows = [
        {
            "question": s["question"],
            "answer": s["answer"],
            "contexts": s["contexts"],
            # 兼容 Ragas 新 schema（user_input / response / retrieved_contexts）
            "user_input": s["question"],
            "response": s["answer"],
            "retrieved_contexts": s["contexts"],
        }
        for s in samples
    ]
    ds = Dataset.from_list(rows)

    logger.info(f"开始 Ragas 评分（{len(rows)} 道题）...")
    try:
        result = await asyncio.to_thread(
            evaluate,
            ds,
            metrics=[faithfulness, answer_relevancy],
            llm=evaluator_llm,
        )
    except Exception as e:
        logger.error(f"Ragas 评分失败: {e}")
        return {}

    # 解析 Ragas 输出（不同版本结构略有差异）
    scores_per_q: dict[str, dict[str, float]] = {}
    try:
        df = result.to_pandas()
        for i, sample in enumerate(samples):
            qid = sample["id"]
            row = df.iloc[i]
            scores_per_q[qid] = {
                "faithfulness": _safe_float(row.get("faithfulness")),
                "answer_relevancy": _safe_float(row.get("answer_relevancy")),
            }
    except Exception as e:
        logger.warning(f"Ragas 输出解析失败，使用兜底: {e}")

    return scores_per_q


def _safe_float(v: Any) -> float:
    """把 NaN / None / 异常值转成 0.0。"""
    try:
        f = float(v)
        if f != f:  # NaN check
            return 0.0
        return f
    except (TypeError, ValueError):
        return 0.0


# ============================================================
# 工程指标汇总
# ============================================================
def compute_engineering_metrics(samples: list[dict]) -> dict[str, Any]:
    """工程层指标，不依赖 Ragas，永远能算。"""
    total = len(samples) or 1

    # 路由准确率：实际选模型 vs 预期复杂度
    route_correct = sum(
        1 for s in samples
        if s["complexity"] == s["expected_complexity"]
    )

    # 工具命中率：调用的工具集和预期工具集的交集 / 并集（Jaccard）
    def jaccard(a: list[str], b: list[str]) -> float:
        sa, sb = set(a), set(b)
        if not sa and not sb:
            return 1.0
        union = sa | sb
        return len(sa & sb) / len(union) if union else 0.0

    tools_jaccard = sum(
        jaccard(s["tools_used"], s["expected_tools"]) for s in samples
    ) / total

    # 代码任务执行成功率
    code_samples = [s for s in samples if "code" in s["expected_tools"]]
    code_success = (
        sum(1 for s in code_samples if s["execution_success"]) / len(code_samples)
        if code_samples else None
    )

    # 平均自愈触发次数
    avg_retries = sum(s["retry_count"] for s in samples) / total

    # 平均耗时
    avg_elapsed = sum(s["elapsed_s"] for s in samples) / total

    # 错误率
    error_rate = sum(1 for s in samples if s["error"]) / total

    return {
        "total_questions": total,
        "route_accuracy": round(route_correct / total, 4),
        "tools_jaccard_mean": round(tools_jaccard, 4),
        "code_success_rate": (round(code_success, 4) if code_success is not None else None),
        "avg_retry_count": round(avg_retries, 3),
        "avg_elapsed_s": round(avg_elapsed, 3),
        "error_rate": round(error_rate, 4),
    }


# ============================================================
# 图表
# ============================================================
def plot_results(
    samples: list[dict],
    ragas_scores: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """画一张分组柱状图：x 轴是 question id，y 轴是各指标分数。"""
    try:
        import matplotlib
        matplotlib.use("Agg")  # 无 GUI 后端
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib 未安装，跳过画图")
        return

    ids = [s["id"] for s in samples]
    faith = [ragas_scores.get(s["id"], {}).get("faithfulness", 0.0) for s in samples]
    relev = [ragas_scores.get(s["id"], {}).get("answer_relevancy", 0.0) for s in samples]

    fig, ax = plt.subplots(figsize=(max(12, len(ids) * 0.4), 5))
    x = range(len(ids))
    bar_w = 0.4
    ax.bar([i - bar_w / 2 for i in x], faith, width=bar_w, label="Faithfulness", color="#4C72B0")
    ax.bar([i + bar_w / 2 for i in x], relev, width=bar_w, label="Answer Relevance", color="#DD8452")

    ax.set_xticks(list(x))
    ax.set_xticklabels(ids, rotation=75, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Ragas Evaluation — Faithfulness vs Answer Relevance")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info(f"图表已保存: {out_path}")


# ============================================================
# CSV 汇总
# ============================================================
def write_summary_csv(samples: list[dict], ragas_scores: dict, path: Path) -> None:
    import csv
    fieldnames = [
        "id", "category", "complexity", "expected_complexity",
        "tools_used", "expected_tools",
        "execution_success", "retry_count",
        "elapsed_s", "error",
        "faithfulness", "answer_relevancy",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in samples:
            scores = ragas_scores.get(s["id"], {})
            row = {k: s.get(k) for k in fieldnames if k in s}
            row["tools_used"] = "|".join(s["tools_used"])
            row["expected_tools"] = "|".join(s["expected_tools"])
            row["faithfulness"] = round(scores.get("faithfulness", 0.0), 4)
            row["answer_relevancy"] = round(scores.get("answer_relevancy", 0.0), 4)
            w.writerow(row)
    logger.info(f"CSV 已保存: {path}")


# ============================================================
# 主流程
# ============================================================
async def main_async(
    *,
    quick: bool = False,
    skip_ragas: bool = False,
    only_category: str | None = None,
) -> None:
    cfg = get_config()

    # 选题
    if quick:
        questions = (
            list(SIMPLE_CODING_QUESTIONS[:2])
            + list(SEARCH_AND_CODE_QUESTIONS[:2])
            + list(COMPLEX_QUESTIONS[:2])
        )
    elif only_category:
        questions = get_questions(category=only_category)
    else:
        questions = get_questions()

    logger.info(f"共 {len(questions)} 道题待评测")
    if not questions:
        logger.error("没有可评测的题目，退出")
        return

    # 编译图（带 SqliteSaver）
    async with create_checkpointer(cfg) as checkpointer:
        graph = compile_graph(cfg, checkpointer=checkpointer)

        samples: list[dict] = []
        for i, q in enumerate(questions, 1):
            logger.info(f"[{i}/{len(questions)}] {q.id} — {q.question[:60]}...")
            sample = await run_one_question(graph, q)
            samples.append(sample)
            ok = "✅" if not sample["error"] and sample["answer"] != "(no answer)" else "❌"
            logger.info(
                f"  {ok} elapsed={sample['elapsed_s']}s "
                f"model={sample['selected_model']} tools={sample['tools_used']} "
                f"retry={sample['retry_count']}"
            )

    # Ragas 评分
    if skip_ragas:
        ragas_scores: dict = {}
        logger.info("--no-ragas 已启用，跳过语义评分")
    else:
        ragas_scores = await run_ragas_scoring(samples, cfg)

    # 工程指标
    eng = compute_engineering_metrics(samples)
    logger.info("=== 工程指标汇总 ===")
    for k, v in eng.items():
        logger.info(f"  {k:24s} = {v}")

    # Ragas 平均
    if ragas_scores:
        faiths = [s.get("faithfulness", 0.0) for s in ragas_scores.values()]
        relevs = [s.get("answer_relevancy", 0.0) for s in ragas_scores.values()]
        avg_faith = sum(faiths) / len(faiths) if faiths else 0.0
        avg_relev = sum(relevs) / len(relevs) if relevs else 0.0
        logger.info("=== Ragas 评分汇总 ===")
        logger.info(f"  faithfulness_mean      = {avg_faith:.4f}")
        logger.info(f"  answer_relevancy_mean  = {avg_relev:.4f}")
        eng["faithfulness_mean"] = round(avg_faith, 4)
        eng["answer_relevancy_mean"] = round(avg_relev, 4)

    # 落盘
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"eval_{ts}.json"
    csv_path = RESULTS_DIR / f"summary_{ts}.csv"
    chart_path = RESULTS_DIR / f"chart_{ts}.png"

    json_path.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "engineering_metrics": eng,
                "ragas_scores": ragas_scores,
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(f"明细已保存: {json_path}")

    write_summary_csv(samples, ragas_scores, csv_path)
    if ragas_scores:
        plot_results(samples, ragas_scores, chart_path)

    logger.info("=== 评测结束 ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="企业级 Agent Ragas 自动化评测")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式：每类 2 道，共 6 道")
    parser.add_argument("--no-ragas", action="store_true",
                        help="跳过 Ragas 语义评分（只跑工程指标）")
    parser.add_argument("--category", choices=("simple", "search_code", "complex"),
                        default=None, help="只跑指定类别")
    args = parser.parse_args()

    try:
        asyncio.run(main_async(
            quick=args.quick,
            skip_ragas=args.no_ragas,
            only_category=args.category,
        ))
    except KeyboardInterrupt:
        logger.info("用户中断")


if __name__ == "__main__":
    main()
