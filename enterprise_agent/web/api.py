"""
api.py — FastAPI Web 服务入口

端点一览：
  POST   /chat                    SSE 流式对话
  GET    /health                  健康检查
  GET    /session/new             创建新会话并返回 thread_id
  GET    /models                  返回当前可用模型信息
  GET    /stats                   评测元数据
  GET    /sessions                当前 IP 的会话列表
  GET    /sessions/search?q=...   全文搜索会话正文
  GET    /sessions/{tid}          某个会话的完整消息历史
  PATCH  /sessions/{tid}          重命名会话
  DELETE /sessions/{tid}          从索引中移除会话
  GET    /                        静态前端页面

安全策略：
  1. X-API-Key 鉴权（默认 "interview-2026"）
  2. slowapi IP 限流（默认 5/minute）
  3. asyncio.timeout 强制 60s 超时
  4. 内部异常不向外暴露堆栈
  5. 会话按 IP 哈希隔离

SSE 事件协议：
  event: thinking   data: {"node": "node_name", "label": "中文节点名"}
  event: token      data: {"text": "..."}
  event: done       data: {"thread_id": "...", "final_answer": "...", "metadata": {...}}
  event: error      data: {"message": "...", "code": "ERR_CODE"}
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sse_starlette.sse import EventSourceResponse

from enterprise_agent.config import get_config
from enterprise_agent.graph import compile_graph
from enterprise_agent.modules.m5_checkpointer import (
    create_checkpointer,
    make_thread_config,
)
from enterprise_agent.modules.m8_streaming import stream_graph
from enterprise_agent.state import create_initial_state

logger = logging.getLogger("enterprise_agent.web.api")

# ----------------------------------------------------------------
# 配置
# ----------------------------------------------------------------
API_KEY = os.getenv("API_KEY", "interview-2026")
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "*").split(",")
RATE_LIMIT = os.getenv("RATE_LIMIT", "5/minute")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "60.0"))

# 节点名 → 中文标签映射，用于前端"思考步骤"动画
NODE_LABELS: dict[str, str] = {
    "reset_turn_state": "初始化会话状态",
    "guard_input": "输入安全检查",
    "reject_input": "输入拦截",
    "router": "任务复杂度路由",
    "task_planner": "规划执行方案",
    "search": "联网搜索",
    "reranker": "语义重排序",
    "code_executor": "代码生成与执行",
    "file_tool": "文件操作",
    "self_correct": "自我纠错",
    "summarize_check": "上下文压缩检查",
    "summarize_compress": "压缩历史上下文",
    "synthesizer": "综合生成回答",
    "guard_output": "输出安全检查",
    "reject_output": "输出拦截",
}

limiter = Limiter(key_func=get_remote_address)


# ----------------------------------------------------------------
# 会话索引文件（SQLite checkpointer 之外的元数据存储）
# ----------------------------------------------------------------
SESSION_INDEX_PATH = Path(
    os.getenv("SESSION_INDEX_PATH", "data/sessions_index.json")
)
_index_lock = asyncio.Lock()


def _hash_ip(ip: str) -> str:
    """SHA256(ip)[:16] 作为软隔离标识。"""
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


def _client_ip_hash(request: Request) -> str:
    return _hash_ip(get_remote_address(request))


def _load_index() -> dict:
    if not SESSION_INDEX_PATH.exists():
        return {}
    try:
        return json.loads(SESSION_INDEX_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("[index] 读取索引失败，使用空索引: %s", e)
        return {}


def _save_index(data: dict) -> None:
    SESSION_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SESSION_INDEX_PATH.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(SESSION_INDEX_PATH)


async def _upsert_session(
    thread_id: str,
    ip_hash: str,
    title: Optional[str] = None,
    inc_message: bool = False,
) -> dict:
    """创建或更新一条会话索引。"""
    async with _index_lock:
        idx = _load_index()
        now = datetime.utcnow().isoformat(timespec="seconds")
        entry = idx.get(thread_id)
        if entry is None:
            entry = {
                "thread_id": thread_id,
                "title": title or f"会话 {now[:16].replace('T', ' ')}",
                "ip_hash": ip_hash,
                "created_at": now,
                "last_active": now,
                "message_count": 0,
            }
        else:
            if title is not None:
                entry["title"] = title
            entry["last_active"] = now
        if inc_message:
            entry["message_count"] = entry.get("message_count", 0) + 1
        idx[thread_id] = entry
        _save_index(idx)
        return entry


async def _delete_session(thread_id: str, ip_hash: str) -> bool:
    async with _index_lock:
        idx = _load_index()
        entry = idx.get(thread_id)
        if not entry or entry.get("ip_hash") != ip_hash:
            return False
        idx.pop(thread_id, None)
        _save_index(idx)
        return True


async def _append_message_meta(thread_id: str, meta: dict) -> None:
    """把一条 AI 回复的 metadata 追加到会话索引项的 messages_meta 数组。"""
    async with _index_lock:
        idx = _load_index()
        entry = idx.get(thread_id)
        if entry is None:
            return
        arr = entry.get("messages_meta")
        if not isinstance(arr, list):
            arr = []
        arr.append(meta)
        entry["messages_meta"] = arr
        idx[thread_id] = entry
        _save_index(idx)


def _list_sessions_for_ip(ip_hash: str) -> list[dict]:
    idx = _load_index()
    items = [v for v in idx.values() if v.get("ip_hash") == ip_hash]
    items.sort(key=lambda x: x.get("last_active", ""), reverse=True)
    return items


# ----------------------------------------------------------------
# 全局应用状态
# ----------------------------------------------------------------
class _AppState:
    graph = None
    checkpointer_ctx = None
    checkpointer = None
    cfg = None


app_state = _AppState()


# ----------------------------------------------------------------
# 生命周期
# ----------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[api] 启动：加载 Config → 建立 checkpointer → 编译图")
    cfg = get_config()
    for warn in cfg.validate():
        logger.warning("[api] 配置警告: %s", warn)

    app_state.cfg = cfg
    app_state.checkpointer_ctx = create_checkpointer(cfg)
    app_state.checkpointer = await app_state.checkpointer_ctx.__aenter__()
    app_state.graph = compile_graph(cfg, checkpointer=app_state.checkpointer)
    logger.info("[api] 就绪，开始接受请求")

    yield

    logger.info("[api] 停机，关闭 checkpointer")
    if app_state.checkpointer_ctx:
        await app_state.checkpointer_ctx.__aexit__(None, None, None)


# ----------------------------------------------------------------
# FastAPI app
# ----------------------------------------------------------------
app = FastAPI(
    title="Enterprise Agent API",
    description="LangGraph 企业级智能编程助手",
    version="2.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ----------------------------------------------------------------
# Pydantic 模型
# ----------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: Optional[str] = Field(None, max_length=64)
    turn_number: int = Field(1, ge=1, le=100)


class NewSessionRequest(BaseModel):
    title: Optional[str] = Field(None, max_length=80)


class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


# ----------------------------------------------------------------
# 鉴权
# ----------------------------------------------------------------
def _check_api_key(x_api_key: Optional[str]) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


# ----------------------------------------------------------------
# GET /
# ----------------------------------------------------------------
@app.get("/")
async def root():
    index = _STATIC_DIR / "index.html"
    if not index.exists():
        return HTMLResponse(
            "<h1>Enterprise Agent</h1><p>index.html 缺失，请检查部署。</p>"
        )
    return FileResponse(
        str(index),
        media_type="text/html; charset=utf-8",
    )


# ----------------------------------------------------------------
# GET /health
# ----------------------------------------------------------------
@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "graph_ready": app_state.graph is not None,
        "checkpointer_ready": app_state.checkpointer is not None,
        "version": "2.0.0",
    }


# ----------------------------------------------------------------
# POST /session/new  — 创建会话索引项；前端在新建时传入用户填写的标题
# ----------------------------------------------------------------
@app.post("/session/new")
async def new_session(
    request: Request,
    payload: Optional[NewSessionRequest] = None,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    thread_id = f"web-{uuid.uuid4().hex[:12]}"
    ip_hash = _client_ip_hash(request)
    title = payload.title if payload else None
    entry = await _upsert_session(thread_id, ip_hash, title=title)
    return entry


# ----------------------------------------------------------------
# GET /sessions  — 当前 IP 的历史会话列表
# ----------------------------------------------------------------
@app.get("/sessions")
async def list_sessions(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    ip_hash = _client_ip_hash(request)
    return {"sessions": _list_sessions_for_ip(ip_hash)}


# ----------------------------------------------------------------
# GET /sessions/search?q=xxx  — 全文搜索（标题 + 消息正文）
# 注意：消息正文搜索会逐个会话调 aget_state，会话多时会变慢
# ----------------------------------------------------------------
@app.get("/sessions/search")
async def search_sessions(
    request: Request,
    q: str,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    if not q.strip():
        return {"sessions": []}
    if app_state.graph is None:
        raise HTTPException(status_code=503, detail="Graph 未就绪")

    ip_hash = _client_ip_hash(request)
    keyword = q.strip().lower()
    candidates = _list_sessions_for_ip(ip_hash)
    matched: list[dict] = []

    for entry in candidates:
        # 1) 标题命中直接收
        if keyword in entry.get("title", "").lower():
            matched.append({**entry, "match": "title"})
            continue
        # 2) 否则去 checkpointer 拉消息正文做匹配
        try:
            cfg = make_thread_config(entry["thread_id"])
            snap = await app_state.graph.aget_state(cfg)
            messages = snap.values.get("messages", []) if snap and snap.values else []
            for msg in messages:
                content = getattr(msg, "content", "") or ""
                if isinstance(content, str) and keyword in content.lower():
                    matched.append({**entry, "match": "content"})
                    break
        except Exception as e:
            logger.warning("[search] 加载 %s 失败: %s", entry["thread_id"], e)

    return {"sessions": matched, "query": q}


# ----------------------------------------------------------------
# GET /sessions/{tid}  — 加载指定会话的完整消息历史
# ----------------------------------------------------------------
@app.get("/sessions/{thread_id}")
async def get_session(
    thread_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    if app_state.graph is None:
        raise HTTPException(status_code=503, detail="Graph 未就绪")

    ip_hash = _client_ip_hash(request)
    idx = _load_index()
    entry = idx.get(thread_id)
    if not entry or entry.get("ip_hash") != ip_hash:
        raise HTTPException(status_code=404, detail="会话不存在")

    cfg = make_thread_config(thread_id)
    snap = await app_state.graph.aget_state(cfg)
    raw_messages: list[BaseMessage] = (
        snap.values.get("messages", []) if snap and snap.values else []
    )

    msgs: list[dict] = []
    ai_index = 0
    metas = entry.get("messages_meta") or []
    for m in raw_messages:
        role = (
            "user" if isinstance(m, HumanMessage)
            else "assistant" if isinstance(m, AIMessage)
            else "system"
        )
        content = getattr(m, "content", "") or ""
        if not isinstance(content, str):
            content = str(content)
        msg_obj: dict = {"role": role, "content": content}
        # 给每条 AI 消息按顺序对齐其 meta（如果有）
        if role == "assistant":
            if ai_index < len(metas):
                msg_obj["metadata"] = metas[ai_index]
            ai_index += 1
        msgs.append(msg_obj)

    return {
        "session": entry,
        "messages": msgs,
        "turn_number": (snap.values.get("turn_number", 0) if snap and snap.values else 0),
    }


# ----------------------------------------------------------------
# PATCH /sessions/{tid}  — 重命名
# ----------------------------------------------------------------
@app.patch("/sessions/{thread_id}")
async def rename_session(
    thread_id: str,
    payload: RenameRequest,
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    ip_hash = _client_ip_hash(request)
    idx = _load_index()
    entry = idx.get(thread_id)
    if not entry or entry.get("ip_hash") != ip_hash:
        raise HTTPException(status_code=404, detail="会话不存在")
    updated = await _upsert_session(thread_id, ip_hash, title=payload.title)
    return updated


# ----------------------------------------------------------------
# DELETE /sessions/{tid}  — 仅从前端索引删除，checkpointer 数据保留
# ----------------------------------------------------------------
@app.delete("/sessions/{thread_id}")
async def delete_session(
    thread_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> dict:
    _check_api_key(x_api_key)
    ip_hash = _client_ip_hash(request)
    ok = await _delete_session(thread_id, ip_hash)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True, "thread_id": thread_id}


# ----------------------------------------------------------------
# GET /models  — 返回当前配置的模型信息，供前端展示
# ----------------------------------------------------------------
@app.get("/models")
async def models(x_api_key: Optional[str] = Header(default=None)) -> dict:
    _check_api_key(x_api_key)
    cfg = app_state.cfg
    if cfg is None:
        raise HTTPException(status_code=503, detail="服务未就绪")
    return {
        "mini": getattr(cfg, "model_name_gpt_mini", "gpt-4o-mini"),
        "full": getattr(cfg, "model_name_gpt_full", "gpt-4o"),
    }


# ----------------------------------------------------------------
# GET /stats  — 评测元数据
# ----------------------------------------------------------------
@app.get("/stats")
async def stats() -> dict:
    results_dir = Path(__file__).parent.parent / "evaluation" / "results"
    if not results_dir.exists():
        return {"available": False, "reason": "未跑过评测"}
    json_files = sorted(results_dir.glob("eval_*.json"), reverse=True)
    if not json_files:
        return {"available": False, "reason": "无评测结果文件"}
    try:
        data = json.loads(json_files[0].read_text(encoding="utf-8"))
        return {
            "available": True,
            "timestamp": json_files[0].stem.replace("eval_", ""),
            "engineering_metrics": data.get("engineering_metrics", {}),
            "sample_count": len(data.get("samples", [])),
        }
    except Exception as e:
        return {"available": False, "reason": str(e)}


# ----------------------------------------------------------------
# POST /chat  — SSE 流式对话（核心端点）
# ----------------------------------------------------------------
@app.post("/chat")
@limiter.limit(RATE_LIMIT)
async def chat(
    request: Request,
    payload: ChatRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> EventSourceResponse:
    """
    SSE 流式对话。

    请求体：
        message      必填，1–2000 字符
        thread_id    可选，为空则自动生成
        turn_number  可选，默认 1

    SSE 事件流：
        thinking  {"node": "node_name", "label": "中文节点名"}
        token     {"text": "chunk"}
        done      {"thread_id": "...", "final_answer": "...", "metadata": {...}}
        error     {"message": "...", "code": "ERR_TIMEOUT|ERR_INTERNAL|ERR_GUARD"}
    """
    _check_api_key(x_api_key)

    if app_state.graph is None:
        raise HTTPException(status_code=503, detail="Graph 未就绪，请稍后重试")

    thread_id = payload.thread_id or f"web-{uuid.uuid4().hex[:12]}"
    ip_hash = _client_ip_hash(request)
    run_config = make_thread_config(thread_id)
    turn = max(1, payload.turn_number)

    # 确保索引中存在该会话（兼容旧前端不调 /session/new 直接发消息）
    await _upsert_session(thread_id, ip_hash)

    if turn == 1:
        initial_state = create_initial_state(
            payload.message, thread_id=thread_id, turn=1
        )
    else:
        initial_state = {
            "messages": [HumanMessage(content=payload.message)],
            "turn_number": turn,
        }

    async def event_generator() -> AsyncIterator[dict]:
        start_t = time.time()
        first_token_t: Optional[float] = None
        seen_nodes: list[str] = []

        try:
            async with asyncio.timeout(REQUEST_TIMEOUT):
                async for ev_type, ev_data in stream_graph(
                    app_state.graph, initial_state, run_config
                ):
                    if ev_type == "token":
                        if first_token_t is None:
                            first_token_t = time.time()
                        yield {
                            "event": "token",
                            "data": json.dumps(
                                {"text": ev_data}, ensure_ascii=False
                            ),
                        }

                    elif ev_type == "node":
                        node_name = ev_data
                        if node_name not in seen_nodes:
                            seen_nodes.append(node_name)
                        yield {
                            "event": "thinking",
                            "data": json.dumps(
                                {
                                    "node": node_name,
                                    "label": NODE_LABELS.get(node_name, node_name),
                                },
                                ensure_ascii=False,
                            ),
                        }

                    elif ev_type == "done":
                        final = await app_state.graph.aget_state(run_config)
                        v = final.values
                        elapsed = round(time.time() - start_t, 2)
                        ttft = (
                            round(first_token_t - start_t, 2)
                            if first_token_t
                            else None
                        )
                        meta_dict = {
                            "elapsed_s": elapsed,
                            "ttft_s": ttft,
                            "selected_model": v.get("selected_model", ""),
                            "tools_used": v.get("tools_needed", []),
                            "retry_count": v.get("retry_count", 0),
                            "execution_success": v.get("execution_success"),
                            "rerank_skipped": v.get("rerank_skipped"),
                            "summary_triggered": v.get("summary_needed"),
                            "nodes_visited": seen_nodes,
                        }
                        # 更新会话索引：last_active + message_count +1，并持久化本轮 meta
                        try:
                            await _upsert_session(
                                thread_id, ip_hash, inc_message=True
                            )
                            await _append_message_meta(thread_id, meta_dict)
                        except Exception as e:
                            logger.warning("[index] 更新失败: %s", e)

                        yield {
                            "event": "done",
                            "data": json.dumps(
                                {
                                    "thread_id": thread_id,
                                    "final_answer": v.get("final_answer", ""),
                                    "metadata": meta_dict,
                                },
                                ensure_ascii=False,
                            ),
                        }

        except asyncio.TimeoutError:
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "message": f"请求超时（>{REQUEST_TIMEOUT:.0f}s），请尝试简化问题",
                        "code": "ERR_TIMEOUT",
                    }
                ),
            }
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.exception("对话执行失败: %s", e)
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "message": f"{type(e).__name__}: {str(e)[:200]}",
                        "code": "ERR_INTERNAL",
                    },
                    ensure_ascii=False,
                ),
            }

    return EventSourceResponse(event_generator())
