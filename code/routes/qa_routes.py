import json
import os
import logging
import asyncio
from uuid import uuid4
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse

from config import DATA_DIR
from models import QueryRequest, FeedbackRequest
import database
import rag_pipeline
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


@router.post("/qa/query")
def qa_query(payload: QueryRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("RAG 问答: kb_id=%s, question=%s, session_id=%s, user=%s",
                payload.kb_id, payload.question[:50], payload.session_id, user["user_id"])

    kb = database.get_kb(payload.kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", payload.kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    try:
        result = rag_pipeline.rag_query(
            kb_id=payload.kb_id,
            question=payload.question,
            session_id=payload.session_id,
            context_turns=3,
        )
    except Exception as exc:
        logger.error("问答失败: kb_id=%s, question=%s", payload.kb_id, payload.question[:50], exc_info=True)
        raise HTTPException(status_code=500, detail=f"问答失败: {exc}")

    answer_id = str(uuid4())
    logger.info("问答完成: answer_id=%s, kb_id=%s, answer_length=%s",
                answer_id, payload.kb_id, len(result.get("answer", "")))
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "answer_id": answer_id,
            **result,
        },
    }


@router.post("/qa/query/stream")
def qa_query_stream(payload: QueryRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("RAG 流式问答: kb_id=%s, question=%s, session_id=%s, user=%s",
                payload.kb_id, payload.question[:50], payload.session_id, user["user_id"])

    kb = database.get_kb(payload.kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", payload.kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    async def generate():
        try:
            for event in rag_pipeline.rag_query_stream(
                kb_id=payload.kb_id,
                question=payload.question,
                session_id=payload.session_id,
                context_turns=3,
            ):
                import json
                line = json.dumps(event, ensure_ascii=False)
                yield f"data: {line}\n\n"
                await asyncio.sleep(0)
        except Exception as exc:
            logger.error("流式问答失败: kb_id=%s, question=%s", payload.kb_id, payload.question[:50], exc_info=True)
            error_data = json.dumps({"type": "error", "data": str(exc)}, ensure_ascii=False)
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        },
    )


@router.post("/qa/feedback")
def qa_feedback(payload: FeedbackRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("保存问答反馈: answer_id=%s, score=%s, user=%s", payload.answer_id, payload.score, user["user_id"])
    feedback_file = os.path.join(DATA_DIR, "feedback.json")
    logger.debug("反馈文件路径: %s", feedback_file)

    feedback = {
        "answer_id": payload.answer_id,
        "score": payload.score,
        "text": payload.text,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    existing = []
    if os.path.exists(feedback_file):
        with open(feedback_file, "r", encoding="utf-8") as f:
            existing = json.load(f)
        logger.debug("已存在反馈记录数: %s", len(existing))

    existing.append(feedback)
    with open(feedback_file, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    logger.info("反馈保存成功: answer_id=%s, score=%s", payload.answer_id, payload.score)
    return {"code": 0, "message": "ok", "data": feedback}


@router.get("/qa/sessions/{kb_id}")
def list_qa_sessions(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询会话列表: kb_id=%s, user=%s", kb_id, user["user_id"])
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    conn = database.get_connection()
    rows = conn.execute(
        "SELECT id, kb_id, title, created_at, updated_at FROM chat_sessions WHERE kb_id = ? ORDER BY updated_at DESC",
        (kb_id,),
    ).fetchall()
    conn.close()
    items = [dict(row) for row in rows]
    logger.debug("获取会话数量: %s", len(items))
    return {"code": 0, "message": "ok", "data": {"items": items}}


@router.get("/qa/sessions/{kb_id}/{session_id}/messages")
def get_qa_session_messages(kb_id: str, session_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("获取会话消息: kb_id=%s, session_id=%s, user=%s", kb_id, session_id, user["user_id"])
    session = database.get_session(session_id)
    if session is None:
        logger.debug("会话不存在: session_id=%s", session_id)
        raise HTTPException(status_code=404, detail="会话不存在")
    if session["kb_id"] != kb_id:
        logger.debug("会话归属不匹配: session_kb=%s, request_kb=%s", session["kb_id"], kb_id)
        raise HTTPException(status_code=403, detail="无权访问该会话")

    messages = database.get_session_messages(session_id)
    logger.debug("获取消息数量: %s", len(messages))
    return {"code": 0, "message": "ok", "data": {"items": messages, "session": session}}


@router.get("/qa/sessions/{kb_id}/search")
def search_qa_history(
    kb_id: str,
    keyword: str,
    sort: str = "match",
    user: dict = Depends(auth.get_current_user),
):
    """在指定知识库内搜索历史问答内容（覆盖用户提问与助手回答）。

    sort: "match"（按匹配度，默认）或 "time"（按时间倒序）
    """
    logger.debug("搜索历史问答: kb_id=%s, keyword=%s, sort=%s, user=%s",
                kb_id, keyword[:50], sort, user["user_id"])

    keyword = (keyword or "").strip()
    if not keyword:
        raise HTTPException(status_code=400, detail="搜索关键词不能为空")

    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    if sort not in ("match", "time"):
        sort = "match"

    items = database.search_session_messages(kb_id, keyword, sort=sort)
    total_matches = sum(s["match_count"] for s in items)
    logger.debug("搜索完成: kb_id=%s, 命中会话数=%s, 命中消息数=%s",
                 kb_id, len(items), total_matches)
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "items": items,
            "total_sessions": len(items),
            "total_matches": total_matches,
            "keyword": keyword,
            "sort": sort,
        },
    }
