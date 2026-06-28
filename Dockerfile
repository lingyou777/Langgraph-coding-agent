# ===========================================
# Enterprise Agent - 生产 Dockerfile
# ===========================================
# 多阶段构建：减小最终镜像体积
# ===========================================

# ---- Stage 1: builder ----
FROM python:3.12-slim AS builder

WORKDIR /build

# 系统依赖（编译某些 wheel 时需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 先复制 requirements 单独装，发挥 Docker 层缓存
COPY requirements.txt .

# 安装到独立目录便于复制
RUN pip install --user --no-cache-dir --upgrade pip && \
    pip install --user --no-cache-dir -r requirements.txt

# ---- Stage 2: runtime ----
FROM python:3.12-slim

WORKDIR /app

# 复制 builder 阶段的 site-packages
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8

# 复制项目代码（不含开发文件，详见 .dockerignore）
COPY enterprise_agent/ ./enterprise_agent/

# 创建可写目录（SQLite 检查点 + 沙箱）
RUN mkdir -p /app/data /app/enterprise_agent/sandbox/workspace && \
    chmod -R 777 /app/data /app/enterprise_agent/sandbox

# 容器内默认数据库路径
ENV SQLITE_DB_PATH=/app/data/checkpoints.db \
    SANDBOX_WORKSPACE=/app/enterprise_agent/sandbox/workspace \
    PORT=8000 \
    LOG_LEVEL=info

EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()"

# 启动 uvicorn
# 关键：不能写死 --port 8000，要让 Render/Railway 等平台用 $PORT 注入
CMD ["sh", "-c", "uvicorn enterprise_agent.web.api:app --host 0.0.0.0 --port ${PORT:-8000} --log-level ${LOG_LEVEL:-info}"]
