# ── 构建阶段 ──
FROM python:3.12-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── 运行阶段 ──
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/celery /usr/local/bin/celery
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn

# 复制代码（.dockerignore 排除 __pycache__、data/、.env）
COPY . .

# 数据目录（挂载卷持久化）
RUN mkdir -p /app/data/uploads

EXPOSE 8013

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8013"]
