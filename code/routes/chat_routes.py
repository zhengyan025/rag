import logging

from fastapi import APIRouter, HTTPException, Depends

from models import RenameSessionRequest
import database
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


@router.get("/chat/sessions")
def list_chat_sessions(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询对话会话列表: kb_id=%s, user=%s", kb_id, user["user_id"])
    items = database.list_sessions(kb_id)
    logger.debug("获取会话数量: %s", len(items))
    return {"code": 0, "message": "ok", "data": {"items": items}}


@router.post("/chat/sessions")
def create_session(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("创建对话会话: kb_id=%s, user=%s", kb_id, user["user_id"])
    session = database.create_session(kb_id)
    logger.info("会话创建成功: session_id=%s, kb_id=%s", session["id"], kb_id)
    return {"code": 0, "message": "ok", "data": session}


@router.patch("/chat/sessions/{session_id}")
def rename_session(session_id: str, payload: RenameSessionRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("重命名会话: session_id=%s, title=%s", session_id, payload.title)
    session = database.get_session(session_id)
    if session is None:
        logger.debug("会话不存在: session_id=%s", session_id)
        raise HTTPException(status_code=404, detail="会话不存在")

    ok = database.rename_session(session_id, payload.title)
    if not ok:
        logger.warning("会话重命名失败: session_id=%s", session_id)
        raise HTTPException(status_code=500, detail="重命名失败")

    logger.info("会话重命名成功: session_id=%s, title=%s", session_id, payload.title)
    return {"code": 0, "message": "ok", "data": {"session_id": session_id, "title": payload.title}}


@router.delete("/chat/sessions/{session_id}")
def delete_session(session_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("删除会话: session_id=%s, user=%s", session_id, user["user_id"])
    session = database.get_session(session_id)
    if session is None:
        logger.debug("会话不存在: session_id=%s", session_id)
        raise HTTPException(status_code=404, detail="会话不存在")

    ok = database.delete_session(session_id)
    if not ok:
        logger.warning("会话删除失败: session_id=%s", session_id)
        raise HTTPException(status_code=500, detail="删除失败")

    logger.info("会话删除成功: session_id=%s", session_id)
    return {"code": 0, "message": "ok", "data": {"session_id": session_id, "deleted": True}}


@router.get("/chat/sessions/{session_id}/messages")
def get_session_messages(session_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("获取会话消息: session_id=%s, user=%s", session_id, user["user_id"])
    session = database.get_session(session_id)
    if session is None:
        logger.debug("会话不存在: session_id=%s", session_id)
        raise HTTPException(status_code=404, detail="会话不存在")

    messages = database.get_session_messages(session_id)
    logger.debug("获取消息数量: %s", len(messages))
    return {"code": 0, "message": "ok", "data": {"items": messages, "session": session}}


@router.delete("/chat/sessions/{session_id}/messages")
def clear_session_messages(session_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("清空会话消息: session_id=%s, user=%s", session_id, user["user_id"])
    session = database.get_session(session_id)
    if session is None:
        logger.debug("会话不存在: session_id=%s", session_id)
        raise HTTPException(status_code=404, detail="会话不存在")

    count = database.clear_session_messages(session_id)
    logger.info("会话消息清空成功: session_id=%s, 清除数量=%s", session_id, count)
    return {"code": 0, "message": "ok", "data": {"session_id": session_id, "cleared": count}}
