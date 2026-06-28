# Enterprise LangGraph Coding Agent

一个基于 LangGraph 的工程化编程 Agent 项目。它不是单轮 LLM 问答，而是把安全检查、任务路由、任务规划、工具调用、代码执行、自愈纠错、记忆持久化、流式输出和自动化评测组织成一张可观测的有状态图。

这个项目的目标是验证一个更接近真实 Agent 系统的设计：用户提出任务后，Agent 会先判断是否安全，再选择合适模型，规划是否需要搜索、执行代码或读写文件；工具执行结果会写回状态，代码失败时可以进入自愈回环，最终通过 FastAPI + SSE 将节点进度和回答流式返回。

## 项目亮点

### 1. 显式状态图，而不是简单 ChatBot

项目使用 LangGraph 将 Agent 拆成 15 个节点，每个节点只负责一个清晰职责：安全护栏、复杂度路由、任务规划、搜索、重排、代码执行、文件操作、记忆压缩、答案综合、输出检查等。

这种设计让 Agent 的控制流更容易观察和调试，也方便扩展新的工具节点、人工审核节点或评测埋点。

### 2. 真实执行代码，并支持失败自愈

代码生成后不会只返回文本，而是在独立工作目录中通过异步子进程真实执行，捕获 stdout、stderr 和生成文件。若执行失败，系统会把错误类型、上次代码和 traceback 写入状态，进入 `self_correct` 节点生成诊断，再回到 `code_executor` 重试。

这让项目从“生成看起来正确的代码”推进到“交付实际运行过的结果”。

### 3. 工程化能力覆盖完整 Agent 链路

项目包含输入/输出安全护栏、模型路由、工具调度、RAG 重排、SQLite/Postgres 检查点持久化、上下文压缩、SSE 流式输出、Web API、测试和评测体系。它更适合作为 Agent 工程能力展示，而不是一个只接 API 的 demo。

### 4. 可评测、可观测

评测脚本不仅看最终回答，还统计路由准确率、工具命中率、代码执行成功率、自愈次数、平均耗时和错误率。Web 端会返回 thinking/token/done 等 SSE 事件，可以观察 Agent 当前经过了哪些节点、用了哪些工具、是否触发自愈。

## 核心模块

| 模块 | 职责 | 关键设计 |
| --- | --- | --- |
| M1 Guardrails | 输入/输出安全过滤 | 中英双语规则，预留 Llama Guard 接口 |
| M2 Router | 任务复杂度分类与模型选择 | simple 使用 `gpt-4o-mini`，complex 使用 `gpt-4o` |
| M3 Tools | 任务规划、搜索、代码执行、文件工具、答案综合 | 规划结果写入状态，由条件边调度工具 |
| M4 Reranker | 搜索结果重排 | BGE reranker，失败时降级不阻塞主流程 |
| M5 Checkpointer | 多轮状态持久化 | SQLite 默认后端，抽象支持 Postgres |
| M6 Summarizer | 长上下文压缩 | token 阈值检测，保留最近消息和历史摘要 |
| M7 Self-Correction | 代码错误自愈 | 诊断与重新生成分离，最多 3 次重试 |
| M8 Streaming | 流式输出 | token 级 SSE，过滤内部节点输出 |

## LangGraph 流程

```text
START
  -> reset_turn_state
  -> guard_input
      unsafe -> reject_input -> END
      safe   -> router
  -> task_planner
  -> search_tool -> reranker
  -> code_executor
      failed and retryable -> self_correct -> code_executor
  -> file_tool
  -> summarize_check
      needed -> summarize_compress
      skip   -> synthesizer
  -> synthesizer
  -> guard_output
      unsafe -> reject_output -> END
      safe   -> END
```

`EnterpriseState` 是全局状态容器。跨轮保留 `messages`、`summary_history`、`thread_id` 等信息；每轮入口会重置工具执行结果、安全标志、路由结果等 per-turn 字段，避免上一轮状态污染本轮判断。

## 目录结构

```text
.
├── enterprise_agent/
│   ├── config.py                  # 集中配置与模型注册
│   ├── state.py                   # EnterpriseState 与每轮状态重置
│   ├── graph.py                   # LangGraph 节点装配中心
│   ├── main.py                    # CLI 入口
│   ├── modules/
│   │   ├── m1_guardrails.py       # 输入/输出护栏
│   │   ├── m2_router.py           # 复杂度路由
│   │   ├── m3_task_planner.py     # 任务规划
│   │   ├── m3_search_tool.py      # Tavily 搜索
│   │   ├── m3_code_executor.py    # Python 沙箱执行
│   │   ├── m3_file_tool.py        # 文件读写
│   │   ├── m3_synthesizer.py      # 最终答案综合
│   │   ├── m3_tool_dispatcher.py  # 条件边路由函数
│   │   ├── m4_reranker.py         # BGE 重排
│   │   ├── m5_checkpointer.py     # SQLite/Postgres 检查点
│   │   ├── m6_summarizer.py       # 记忆压缩
│   │   ├── m7_self_correction.py  # 自愈回环
│   │   └── m8_streaming.py        # token 级流式输出
│   ├── web/
│   │   ├── api.py                 # FastAPI + SSE 后端
│   │   └── static/index.html      # 单页前端
│   └── evaluation/
│       ├── test_questions.py      # 评测题集
│       └── ragas_eval.py          # 自动化评测脚本
├── tests/                         # pytest 测试
├── Dockerfile
├── render.yaml
├── requirements.txt
└── .env.example
```

## 本地运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

至少需要配置：

```bash
OPENAI_API_KEY_GPT=your_openai_key
TAVILY_API_KEY=your_tavily_key
API_KEY=your_web_api_key
```

### 3. CLI 运行

```bash
python -m enterprise_agent.main
```

### 4. Web 运行

```bash
uvicorn enterprise_agent.web.api:app --host 0.0.0.0 --port 8000
```

浏览器访问：

```text
http://localhost:8000
```

### 5. Docker 运行

```bash
docker build -t enterprise-agent .
docker run -d --env-file .env -p 8000:8000 enterprise-agent
```

## 测试

```bash
pytest tests/ -v
```

运行单个模块测试：

```bash
pytest tests/test_m7_self_correction.py -v
```

## 评测

快速评测：

```bash
python -m enterprise_agent.evaluation.ragas_eval --quick
```

完整评测：

```bash
python -m enterprise_agent.evaluation.ragas_eval
```

评测结果会输出到：

```text
enterprise_agent/evaluation/results/
```

已有一次完整评测样例：

| 指标 | 结果 |
| --- | --- |
| 题目数量 | 30 |
| 错误率 | 0.0 |
| 工具命中率 Jaccard | 0.9333 |
| 代码执行成功率 | 1.0 |
| 路由准确率 | 0.7 |
| 平均自愈次数 | 0.067 |
| 平均耗时 | 22.928s |

## API 概览

FastAPI 服务提供以下核心接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/chat` | SSE 流式对话 |
| `GET` | `/health` | 健康检查 |
| `POST` | `/session/new` | 创建新会话 |
| `GET` | `/sessions` | 获取当前用户会话列表 |
| `GET` | `/sessions/{thread_id}` | 获取会话历史 |
| `PATCH` | `/sessions/{thread_id}` | 重命名会话 |
| `DELETE` | `/sessions/{thread_id}` | 删除会话索引 |
| `GET` | `/models` | 查看模型配置 |
| `GET` | `/stats` | 查看最近评测统计 |

`/chat` 的 SSE 事件包括：

```text
event: thinking  # 当前经过的 LangGraph 节点
event: token     # 面向用户的回答 token
event: done      # 最终回答和 metadata
event: error     # 超时或内部错误
```

## 技术栈

- LangGraph / LangChain
- OpenAI GPT-4o-mini / GPT-4o
- Tavily Search API
- FlagEmbedding BGE Reranker
- AsyncSqliteSaver / AsyncPostgresSaver
- FastAPI / SSE / slowapi
- pytest / pytest-asyncio
- Ragas / pandas / matplotlib
- Docker / Render

## 设计取舍与当前边界

这个项目按工程化 Agent 的思路设计，但仍是学习与面试展示项目，当前边界如下：

- 代码执行沙箱当前是原型级隔离，能处理超时和工作目录隔离，但不满足生产安全；生产会用容器/微虚拟机、禁网、CPU/内存/PID 限额、只读根文件系统、环境变量隔离和审计。
- 安全护栏主要依赖规则匹配，并预留 Llama Guard 接口；生产环境应接入真实安全分类模型和更严格的输出审计。
- RAG 重排和搜索依赖外部 API 与本地模型，首次运行可能受网络、模型下载和机器性能影响。
- 评测覆盖了工程指标和部分语义指标，但还可以继续扩展更多真实开发任务、多轮任务和人工标注集。

## License

MIT
