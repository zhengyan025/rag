import os
import logging

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends

from config import UPLOAD_DIR
import database
import text_parser
import embedding
import milvus_ops
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# 批量上传文件数量上限
MAX_BATCH_UPLOAD_FILES = 50
# 支持的文件扩展名
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def _build_index(doc_id: str, kb_id: str, filename: str) -> dict:
    logger.debug("开始构建索引: doc_id=%s, kb_id=%s, filename=%s", doc_id, kb_id, filename)
    doc = database.get_document(doc_id)
    if doc is None:
        logger.debug("文档不存在: doc_id=%s", doc_id)
        raise HTTPException(status_code=404, detail={"code": 40402, "message": "文档不存在"})

    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    if not os.path.exists(doc["path"]):
        logger.debug("文档文件不存在: %s", doc["path"])
        raise HTTPException(status_code=404, detail="文档文件不存在")

    chunks = text_parser.parse_and_split(
        doc["path"],
        chunk_size=kb["chunk_size"],
        chunk_overlap=kb["chunk_overlap"],
    )
    total = len(chunks)
    logger.debug("文档分块完成: doc_id=%s, 总块数=%s", doc_id, total)
    if total == 0:
        logger.warning("文档分块结果为空: doc_id=%s", doc_id)
        return {"total_chunks": 0, "indexed_chunks": 0}

    database.delete_chunks_for_doc(doc_id)
    saved = database.save_chunks(doc_id, kb_id, chunks)
    logger.debug("Chunk 保存到数据库: doc_id=%s, 保存数量=%s", doc_id, saved)

    rows = []
    for chunk in chunks:
        try:
            emb = embedding.bge_model.embed(chunk["content"])
            dense_vec = embedding.get_dense_vector(emb)
            sparse_vec = embedding.get_sparse_vector(emb)

            if chunk["chunk_index"] == 0:
                dense_preview = dense_vec[:5] if isinstance(dense_vec, list) else list(dense_vec)[:5]
                sparse_nnz = len(sparse_vec) if isinstance(sparse_vec, dict) else (
                    sum(1 for v in sparse_vec if v != 0) if isinstance(sparse_vec, (list, tuple)) else 0
                )
                logger.debug("[向量信息] chunk #0: dense 前5值 = %s, sparse 非零维度数 = %s", dense_preview, sparse_nnz)

            rows.append({
                "pk": f"{doc_id}_{chunk['chunk_index']}",
                "kb_id": kb_id,
                "source": filename,
                "chunk_index": chunk["chunk_index"],
                "text": chunk["content"],
                "dense": dense_vec,
                "sparse": sparse_vec,
            })
        except Exception as exc:
            logger.warning("chunk #%s 向量生成失败: %s", chunk['chunk_index'], exc)

    indexed = 0
    if rows:
        milvus_ops.upsert_vectors(rows)
        indexed = len(rows)
        logger.debug("Milvus 向量写入完成: doc_id=%s, 索引数量=%s", doc_id, indexed)

    database.update_doc_chunk_count(doc_id)
    database.update_kb_chunk_count(kb_id)

    logger.info("索引构建完成: doc_id=%s, total=%s, indexed=%s", doc_id, total, indexed)
    return {"total_chunks": total, "indexed_chunks": indexed}


@router.post("/documents/upload")
async def upload_document(
    kb_id: str = Form(...),
    file: UploadFile = File(...),
    user: dict = Depends(auth.get_current_user),
):
    logger.info("上传文档: kb_id=%s, filename=%s, user=%s", kb_id, file.filename, user["user_id"])

    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    if not file.filename:
        logger.warning("文件名为空")
        raise HTTPException(status_code=400, detail="文件名不能为空")

    safe_filename = os.path.basename(file.filename)
    ext = os.path.splitext(safe_filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        logger.warning("不支持的文件类型: %s", ext)
        raise HTTPException(status_code=400, detail="仅支持 PDF / DOCX / TXT / MD 文件")

    dest_path = os.path.join(UPLOAD_DIR, safe_filename)
    logger.debug("文件保存路径: %s", dest_path)
    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk_data = await file.read(1024 * 1024)
                if not chunk_data:
                    break
                f.write(chunk_data)
    except Exception as exc:
        logger.error("文件保存失败: %s", dest_path, exc_info=True)
        raise HTTPException(status_code=500, detail=f"保存文件失败: {exc}")
    finally:
        await file.close()

    file_size = os.path.getsize(dest_path)
    logger.debug("文件大小: %s bytes", file_size)

    doc = database.create_document(
        kb_id=kb_id,
        filename=safe_filename,
        path=dest_path,
        file_size=file_size,
    )
    if doc is None:
        os.remove(dest_path)
        logger.warning("文档已存在，删除临时文件: %s", safe_filename)
        raise HTTPException(
            status_code=409,
            detail={"code": 40902, "message": f"文件 '{safe_filename}' 已存在于该知识库中"},
        )

    database.update_kb_doc_count(kb_id)
    logger.debug("知识库文档计数更新: kb_id=%s", kb_id)

    kb = database.get_kb(kb_id)
    task = database.create_upload_task(
        kb_id=kb_id, doc_id=doc["doc_id"], filename=safe_filename,
        filepath=dest_path, chunk_size=kb["chunk_size"],
        chunk_overlap=kb["chunk_overlap"],
    )
    logger.debug("创建上传任务: task_id=%s, doc_id=%s", task["task_id"], doc["doc_id"])

    try:
        from tasks import process_upload_task
        process_upload_task.delay(task["task_id"])
        logger.debug("任务发送到 Celery 队列: task_id=%s", task["task_id"])
    except Exception as exc:
        database.delete_upload_task_raw(task["task_id"])
        logger.error("任务队列不可用，回滚任务: task_id=%s", task["task_id"], exc_info=True)
        raise HTTPException(status_code=503,
                            detail=f"任务队列暂时不可用，请稍后重试: {exc}")

    logger.info("文档上传成功: doc_id=%s, filename=%s, task_id=%s", doc["doc_id"], safe_filename, task["task_id"])
    return {
        "code": 0, "message": "ok",
        "data": {
            **doc,
            "task_id": task["task_id"],
            "status": "uploaded",
            "step_message": task["step_message"],
        },
    }


async def _process_one_batch_file(kb_id: str, kb: dict, file: UploadFile) -> dict:
    """处理批量上传中的单个文件：保存→建文档记录→创建任务→发送到 Celery。

    单个文件失败不影响其他文件。返回单个文件的处理结果摘要。
    """
    result = {
        "filename": os.path.basename(file.filename or ""),
        "status": "failed",
        "step_message": "",
        "error_message": "",
        "doc_id": None,
        "task_id": None,
    }

    if not file.filename:
        result["error_message"] = "文件名为空"
        return result

    safe_filename = os.path.basename(file.filename)
    ext = os.path.splitext(safe_filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        result["error_message"] = f"不支持的文件类型: {ext}"
        return result

    dest_path = os.path.join(UPLOAD_DIR, safe_filename)
    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk_data = await file.read(1024 * 1024)
                if not chunk_data:
                    break
                f.write(chunk_data)
    except Exception as exc:
        logger.error("批量上传-文件保存失败: %s", dest_path, exc_info=True)
        result["error_message"] = f"保存文件失败: {exc}"
        return result
    finally:
        await file.close()

    file_size = os.path.getsize(dest_path)

    doc = database.create_document(
        kb_id=kb_id,
        filename=safe_filename,
        path=dest_path,
        file_size=file_size,
    )
    if doc is None:
        # 同知识库文件名重复，删除刚保存的临时文件
        try:
            os.remove(dest_path)
        except OSError:
            pass
        result["error_message"] = f"文件 '{safe_filename}' 已存在于该知识库中"
        result["step_message"] = "文件名重复"
        return result

    database.update_kb_doc_count(kb_id)

    task = database.create_upload_task(
        kb_id=kb_id, doc_id=doc["doc_id"], filename=safe_filename,
        filepath=dest_path, chunk_size=kb["chunk_size"],
        chunk_overlap=kb["chunk_overlap"],
    )

    try:
        from tasks import process_upload_task
        process_upload_task.delay(task["task_id"])
    except Exception as exc:
        # Celery 不可用：回滚任务记录，但文档已保存
        database.delete_upload_task_raw(task["task_id"])
        result["error_message"] = f"任务队列暂时不可用: {exc}"
        result["doc_id"] = doc["doc_id"]
        return result

    logger.info("批量上传-文件入队成功: filename=%s, doc_id=%s, task_id=%s",
                safe_filename, doc["doc_id"], task["task_id"])
    result["status"] = "uploaded"
    result["step_message"] = task["step_message"]
    result["doc_id"] = doc["doc_id"]
    result["task_id"] = task["task_id"]
    return result


@router.post("/documents/upload/batch")
async def upload_documents_batch(
    kb_id: str = Form(...),
    files: list[UploadFile] = File(...),
    user: dict = Depends(auth.get_current_user),
):
    """批量上传文档。每个文件独立走完整的 上传→解析→向量化 流程。

    - 单次最多 50 个文件
    - 支持 PDF / DOCX / TXT / MD
    - 单个文件失败不影响其他文件
    - 返回每个文件的处理结果汇总
    """
    logger.info("批量上传文档: kb_id=%s, 文件数=%s, user=%s",
                kb_id, len(files), user["user_id"])

    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    if len(files) > MAX_BATCH_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail={"code": 40001, "message": f"单次最多上传 {MAX_BATCH_UPLOAD_FILES} 个文件，当前为 {len(files)} 个"},
        )

    if len(files) == 0:
        raise HTTPException(status_code=400, detail="请至少选择一个文件")

    results = []
    for file in files:
        # 每个文件独立处理，异常不中断后续文件
        try:
            res = await _process_one_batch_file(kb_id, kb, file)
        except Exception as exc:
            logger.error("批量上传-处理文件异常: %s", getattr(file, 'filename', ''), exc_info=True)
            res = {
                "filename": os.path.basename(getattr(file, 'filename', '') or ''),
                "status": "failed",
                "step_message": "",
                "error_message": f"处理异常: {exc}",
                "doc_id": None,
                "task_id": None,
            }
            try:
                await file.close()
            except Exception:
                pass
        results.append(res)

    succeeded = sum(1 for r in results if r["status"] == "uploaded")
    failed = len(results) - succeeded
    logger.info("批量上传完成: kb_id=%s, 成功=%s, 失败=%s", kb_id, succeeded, failed)

    # 刷新知识库元数据（doc_count 已在每个文件成功时更新，这里刷新 chunk_count 兜底）
    database.update_kb_doc_count(kb_id)

    return {
        "code": 0,
        "message": "ok",
        "data": {
            "items": results,
            "total": len(results),
            "succeeded": succeeded,
            "failed": failed,
        },
    }


@router.post("/documents/{doc_id}/index")
def build_index(doc_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("手动构建索引: doc_id=%s, user=%s", doc_id, user["user_id"])
    doc = database.get_document(doc_id)
    if doc is None:
        logger.debug("文档不存在: doc_id=%s", doc_id)
        raise HTTPException(status_code=404, detail={"code": 40402, "message": "文档不存在"})

    try:
        result = _build_index(doc_id, doc["kb_id"], doc["filename"])
        return {
            "code": 0,
            "message": "ok",
            "data": {
                "doc_id": doc_id,
                "index_status": "completed" if result["indexed_chunks"] > 0 else "failed",
                **result,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("索引构建失败: doc_id=%s", doc_id, exc_info=True)
        raise HTTPException(status_code=500, detail=f"索引构建失败: {exc}")


@router.get("/documents")
def list_documents(kb_id: str, user: dict = Depends(auth.get_current_user)):
    def _ensure_kb_access(kb_id: str, user: dict) -> dict:
        kb = database.get_kb(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})
        if user["role"] == "admin":
            return kb
        perm = auth.check_kb_permission(user["user_id"], kb_id)
        if not perm:
            raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在或无权访问"})
        return kb

    logger.debug("查询文档列表: kb_id=%s, user=%s", kb_id, user["user_id"])
    _ensure_kb_access(kb_id, user)
    items = database.list_documents(kb_id)
    logger.debug("获取文档数量: %s", len(items))
    for doc in items:
        tasks = database.get_tasks_by_doc_id(doc["doc_id"])
        if tasks:
            latest = tasks[0]
            doc["task_status"] = latest["status"]
            doc["task_step_message"] = latest["step_message"] or ""
        else:
            doc["task_status"] = "completed"
            doc["task_step_message"] = ""
    return {"code": 0, "message": "ok", "data": {"items": items}}


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("删除文档: doc_id=%s, user=%s", doc_id, user["user_id"])
    doc = database.delete_document(doc_id)
    if doc is None:
        logger.warning("文档删除失败，不存在: doc_id=%s", doc_id)
        raise HTTPException(status_code=404, detail={"code": 40402, "message": "文档不存在"})

    if doc.get("path") and os.path.exists(doc["path"]):
        os.remove(doc["path"])
        logger.debug("删除物理文件: %s", doc["path"])

    try:
        milvus_ops.delete_vectors_for_doc(doc["kb_id"], doc["filename"])
        logger.debug("删除 Milvus 向量: kb_id=%s, filename=%s", doc["kb_id"], doc["filename"])
    except Exception as exc:
        logger.warning("删除 Milvus 向量失败: %s", exc)

    database.delete_chunks_for_doc(doc_id)
    logger.debug("删除数据库 chunk 记录: doc_id=%s", doc_id)

    database.update_kb_doc_count(doc["kb_id"])
    database.update_kb_chunk_count(doc["kb_id"])

    logger.info("文档删除成功: doc_id=%s", doc_id)
    return {"code": 0, "message": "ok", "data": {"doc_id": doc_id, "deleted": True}}


@router.post("/documents/{doc_id}/preview-chunks")
def preview_chunks(doc_id: str, chunk_size: int = Form(800), chunk_overlap: int = Form(100), user: dict = Depends(auth.get_current_user)):
    logger.debug("预览文档分块: doc_id=%s, chunk_size=%s, chunk_overlap=%s", doc_id, chunk_size, chunk_overlap)
    doc = database.get_document(doc_id)
    if doc is None:
        logger.debug("文档不存在: doc_id=%s", doc_id)
        raise HTTPException(status_code=404, detail={"code": 40402, "message": "文档不存在"})

    if not os.path.exists(doc["path"]):
        logger.debug("文档文件不存在: %s", doc["path"])
        raise HTTPException(status_code=404, detail="文档文件不存在")

    chunks = text_parser.parse_and_split(doc["path"], chunk_size, chunk_overlap)
    logger.debug("分块预览完成: doc_id=%s, 块数=%s", doc_id, len(chunks))

    return {
        "code": 0,
        "message": "ok",
        "data": {
            "doc": doc,
            "chunks": chunks,
            "total_chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    }
