"""
Celery 异步任务：文档上传 → 解析 → 向量化 → 入库。

核心流程：
  1. FastAPI 收到文件，保存到磁盘，创建任务记录
  2. 通过 Celery 将任务发送到 Redis 队列
  3. Celery Worker 从队列取出任务，执行解析+向量化
  4. 每个阶段更新任务状态和进度

状态机：
  uploaded → parsing → indexing → completed
                              ↘ failed（回滚已插入数据）

设计原则：
  - 全有或全无：任何 chunk 向量生成失败（重试后仍失败）→ 回滚所有已插入数据 → 标记 failed
  - 每个 chunk 最多重试 3 次
  - Worker 崩溃保护：Celery time_limit + SoftTimeLimitExceeded
  - 任务取消：_update_task() 写入前检测外部取消，防止覆盖 delete_document 的状态
"""
import os
import sys
import time
import traceback
from uuid import uuid4
from datetime import datetime

# 确保 Worker 不管从哪个目录启动都能找到同目录模块
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded

from config import (
    CELERY_BROKER_URL, CELERY_RESULT_BACKEND, UPLOAD_TASK_QUEUE,
    PARSE_TIMEOUT, INDEX_TIMEOUT,
    CHAT_DB_PATH, UPLOAD_DIR, DATA_DIR,
)

# ── Celery 实例 ───────────────────────────────────────

celery_app = Celery(
    "rag_worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

# ── Celery 配置 ──────────────────────────────────────
# -P gevent 解决 Windows 上 solo 池的消费者循环 bug
# 启动命令：celery -A tasks.celery_app worker -Q upload_queue -l info -P gevent -c 3
celery_app.conf.update(
    task_acks_late=True,            # 任务执行完成后才确认，防止 Worker 崩溃丢失
    task_reject_on_worker_lost=True, # Worker 丢失时拒绝任务，触发重新入队
)

# ── 常量 ──────────────────────────────────────────────

CHUNK_EMBED_RETRY = 3          # 单个 chunk 向量生成最大重试次数
CHUNK_EMBED_RETRY_DELAY = 2    # 重试间隔（秒）
TASK_SOFT_TIME_LIMIT = 1200    # Celery 软超时（20 分钟）
TASK_HARD_TIME_LIMIT = 1500    # Celery 硬超时（25 分钟）

# ── 任务取消机制 ──────────────────────────────────────

class TaskCancelled(Exception):
    """任务被外部取消（如文档被删除时，delete_document 将任务标记为 failed）。"""
    pass


def _check_task_cancelled(task_id: str):
    """
    检查任务是否已被外部取消。
    delete_document 会将 parsing/indexing 任务标记为 failed，
    step_message 包含 '文档已被删除'。
    """
    import sqlite3
    conn = sqlite3.connect(CHAT_DB_PATH)
    row = conn.execute(
        "SELECT status, step_message FROM upload_tasks WHERE task_id = ?",
        (task_id,)
    ).fetchone()
    conn.close()
    if row is None:
        raise TaskCancelled("任务记录已被删除")
    status, step_message = row
    if status == "failed" and step_message and "文档已被删除" in step_message:
        raise TaskCancelled(step_message)


# ── 任务处理函数 ───────────────────────────────────────

def _update_task(task_id, status, progress, step_message="", error_message=""):
    """
    更新任务状态到数据库。
    写入前先检查任务是否已被外部取消。
    如果已被取消，抛出 TaskCancelled 而非覆盖取消状态。
    """
    import sqlite3
    conn = sqlite3.connect(CHAT_DB_PATH)
    current = conn.execute(
        "SELECT status, step_message FROM upload_tasks WHERE task_id = ?",
        (task_id,)
    ).fetchone()
    if current is None:
        conn.close()
        raise TaskCancelled("任务记录已被删除")
    cur_status, cur_step = current
    if cur_status == "failed" and cur_step and "文档已被删除" in cur_step:
        conn.close()
        raise TaskCancelled(cur_step)
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "UPDATE upload_tasks SET status=?, progress=?, step_message=?, "
        "error_message=?, updated_at=?, finished_at=? WHERE task_id=?",
        (status, progress, step_message, error_message, now,
         now if status in ("completed", "failed") else None, task_id),
    )
    conn.commit()
    conn.close()


def _cleanup_inserted_vectors(kb_id, doc_id, filename):
    """回滚已插入的 Milvus 向量和 SQLite chunk 数据。"""
    try:
        import milvus_ops
        milvus_ops.delete_vectors_for_doc(kb_id, filename)
    except Exception as exc:
        print(f"[task] 清理 Milvus 向量失败（可忽略）: {exc}")
    try:
        import database
        database.delete_chunks_for_doc(doc_id)
    except Exception as exc:
        print(f"[task] 清理 chunks 失败（可忽略）: {exc}")


@celery_app.task(
    name="process_upload",
    queue=UPLOAD_TASK_QUEUE,
    soft_time_limit=TASK_SOFT_TIME_LIMIT,
    time_limit=TASK_HARD_TIME_LIMIT,
)
def process_upload_task(task_id: str):
    """
    Celery 任务：处理文件上传的完整流程。
    全有或全无：任何 chunk 失败 → 回滚所有已插入数据 → 标记 failed
    """
    kb_id = doc_id = filename = None
    current_progress = 0

    try:
        # 1. 加载任务信息
        import sqlite3
        conn = sqlite3.connect(CHAT_DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM upload_tasks WHERE task_id = ?", (task_id,)).fetchone()
        conn.close()

        if row is None:
            return {"status": "error", "message": "任务不存在"}

        task = dict(row)
        kb_id = task["kb_id"]
        doc_id = task["doc_id"]
        filename = task["filename"]
        filepath = task["filepath"]
        chunk_size = task["chunk_size"]
        chunk_overlap = task["chunk_overlap"]

        if not os.path.exists(filepath):
            _update_task(task_id, "failed", 0, "文件不存在")
            return {"status": "failed", "message": "文件不存在"}

        # ✅ 检查点 1：确认任务未被外部取消
        _check_task_cancelled(task_id)

        # 2. 解析文档
        _update_task(task_id, "parsing", 20, "正在解析文档...")
        current_progress = 20

        start_time = time.time()
        from text_parser import parse_and_split
        chunks = parse_and_split(filepath, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        if time.time() - start_time > PARSE_TIMEOUT:
            _update_task(task_id, "failed", 20, "解析超时",
                         f"解析耗时超过 {PARSE_TIMEOUT} 秒")
            return {"status": "failed", "message": "解析超时"}

        if not chunks:
            _update_task(task_id, "failed", 20, "未解析到文本内容")
            return {"status": "failed", "message": "未解析到内容"}

        # ✅ 检查点 2：解析完成后确认文档未被删除
        _check_task_cancelled(task_id)

        # 3. 生成向量（带重试）
        _update_task(task_id, "indexing", 50,
                     f"正在向量化（共 {len(chunks)} 个块）...")
        current_progress = 50

        import embedding
        import milvus_ops


        rows = [ ]


        failed_chunks = [ ]


        for i, chunk in enumerate(chunks):
            chunk_data = None
            last_error = None

            # 每个 chunk 最多重试 CHUNK_EMBED_RETRY 次
            for attempt in range(1, CHUNK_EMBED_RETRY + 1):
                try:
                    emb = embedding.bge_model.embed(chunk["content"])
                    chunk_data = {
                        "pk": f"{doc_id}_{chunk['chunk_index']}",
                        "kb_id": kb_id,
                        "source": filename,
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["content"],
                        "dense": embedding.get_dense_vector(emb),
                        "sparse": embedding.get_sparse_vector(emb),
                    }
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt < CHUNK_EMBED_RETRY:
                        time.sleep(CHUNK_EMBED_RETRY_DELAY)

            if chunk_data is not None:
                rows.append(chunk_data)
            else:
                failed_chunks.append((i, str(last_error)[:100]))

            # 更新进度
            progress = 50 + int((i + 1) / len(chunks) * 45)
            if progress > current_progress:
                current_progress = progress
                _update_task(task_id, "indexing", progress,
                             f"向量化进度: {i+1}/{len(chunks)}")

            # ✅ 检查点 3：每 5 个 chunk 显式检查一次
            if (i + 1) % 5 == 0:
                _check_task_cancelled(task_id)

        # 超时检查
        if time.time() - start_time > INDEX_TIMEOUT:
            _update_task(task_id, "failed", current_progress, "向量化超时",
                         f"总耗时超过 {INDEX_TIMEOUT} 秒")
            return {"status": "failed", "message": "向量化超时"}

        # 全有或全无：任何 chunk 失败 → 回滚 → 标记 failed
        if failed_chunks:
            error_detail = "; ".join(
                [f"chunk#{idx}: {err}" for idx, err in failed_chunks[:5]])
            _update_task(task_id, "failed", current_progress,
                         f"向量生成失败（{len(failed_chunks)}/{len(chunks)} 个块失败）",
                         f"已重试 {CHUNK_EMBED_RETRY} 次。{error_detail}")
            _cleanup_inserted_vectors(kb_id, doc_id, filename)
            return {"status": "failed",
                    "message": f"{len(failed_chunks)} 个块向量化失败，已回滚"}

        # ✅ 检查点 4：写入 Milvus 前最后确认
        _check_task_cancelled(task_id)

        # 4. 写入 Milvus
        try:
            if rows:
                milvus_ops.upsert_vectors(rows)
        except Exception as exc:
            _update_task(task_id, "failed", current_progress,
                         "Milvus 写入失败", str(exc)[:200])
            return {"status": "failed",
                    "message": f"Milvus 写入失败: {exc}"}

        # 5. 保存 chunk 到 SQLite + 更新统计
        import database
        database.save_chunks(doc_id, kb_id, chunks)
        database.update_doc_chunk_count(doc_id)
        database.update_kb_chunk_count(kb_id)
        database.update_kb_doc_count(kb_id)

        _update_task(task_id, "completed", 100, "完成", "")
        return {"status": "completed",
                "total_chunks": len(chunks), "indexed_chunks": len(rows)}

    except SoftTimeLimitExceeded:
        # Celery 软超时：优雅退出
        _update_task(task_id, "failed", current_progress, "任务超时",
                     f"超过 {TASK_SOFT_TIME_LIMIT} 秒，被 Celery 终止")
        if kb_id and doc_id and filename:
            _cleanup_inserted_vectors(kb_id, doc_id, filename)
        return {"status": "failed", "message": "任务超时"}

    except TaskCancelled as exc:
        # 文档被删除导致任务取消
        # 不调用 _update_task()——delete_document 已经设置了最终的 failed 状态
        print(f"[task] 任务 {task_id} 被取消: {exc}")
        if kb_id and doc_id and filename:
            _cleanup_inserted_vectors(kb_id, doc_id, filename)
        return {"status": "cancelled", "message": str(exc)}

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)[:200]}"
        # 先检查是否已被外部取消，避免覆盖友好的取消消息
        try:
            _check_task_cancelled(task_id)
        except TaskCancelled as cancel_exc:
            if kb_id and doc_id and filename:
                _cleanup_inserted_vectors(kb_id, doc_id, filename)
            return {"status": "cancelled", "message": str(cancel_exc)}
        _update_task(task_id, "failed", current_progress, "任务异常", error_msg)
        if kb_id and doc_id and filename:
            _cleanup_inserted_vectors(kb_id, doc_id, filename)
        return {"status": "failed", "message": error_msg}
