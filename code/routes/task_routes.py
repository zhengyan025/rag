import sqlite3
import logging
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends

from config import CHAT_DB_PATH
import database
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


@router.get("/upload-tasks/{task_id}")
def get_upload_task(task_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询任务状态: task_id=%s, user=%s", task_id, user["user_id"])
    task = database.get_upload_task(task_id)
    if task is None:
        logger.debug("任务不存在: task_id=%s", task_id)
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"code": 0, "message": "ok", "data": task}


@router.get("/upload-tasks")
def list_upload_tasks(kb_id: str | None = None, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询任务列表: kb_id=%s, user=%s", kb_id, user["user_id"])
    items = database.list_upload_tasks(kb_id)
    logger.debug("获取任务数量: %s", len(items))
    return {"code": 0, "message": "ok", "data": {"items": items}}


@router.delete("/upload-tasks/{task_id}")
def delete_upload_task(task_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("删除任务: task_id=%s, user=%s", task_id, user["user_id"])
    ok = database.delete_upload_task(task_id)
    if not ok:
        logger.warning("任务删除失败，不存在或状态不允许: task_id=%s", task_id)
        raise HTTPException(status_code=400, detail="任务不存在或状态不允许删除")
    logger.info("任务删除成功: task_id=%s", task_id)
    return {"code": 0, "message": "ok", "data": {"task_id": task_id, "deleted": True}}


@router.post("/upload-tasks/{task_id}/retry")
def retry_upload_task(task_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("重试任务: task_id=%s, user=%s", task_id, user["user_id"])
    task = database.retry_upload_task(task_id)
    if task is None:
        logger.debug("任务无法重试: task_id=%s", task_id)
        raise HTTPException(status_code=400,
                            detail="任务不存在、状态不是 failed 或文档已被删除，无法重试")

    try:
        from tasks import process_upload_task
        process_upload_task.delay(task_id)
        logger.debug("任务重新发送到 Celery 队列: task_id=%s", task_id)
    except Exception as exc:
        now = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(CHAT_DB_PATH) as conn:
            conn.execute(
                "UPDATE upload_tasks SET status='failed', "
                "step_message='重试失败', error_message=?, updated_at=? "
                "WHERE task_id=?",
                (f"任务队列不可用: {exc}", now, task_id),
            )
            conn.commit()
        logger.error("任务队列不可用，恢复任务为失败状态: task_id=%s", task_id, exc_info=True)
        raise HTTPException(status_code=503,
                            detail=f"任务队列暂时不可用，请稍后重试: {exc}")

    logger.info("任务重试成功: task_id=%s", task_id)
    return {"code": 0, "message": "ok",
            "data": {"task_id": task_id, "status": "uploaded"}}
