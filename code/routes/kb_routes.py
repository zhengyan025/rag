from fastapi import APIRouter, HTTPException, Depends
import logging

from models import KnowledgeBaseCreateRequest, KnowledgeBaseUpdateRequest, RecallTestRequest
import database
import milvus_ops
import rag_pipeline
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


def _ensure_kb_access(kb_id: str, user: dict) -> dict:
    logger.debug("检查知识库访问权限: kb_id=%s, user=%s", kb_id, user["user_id"])
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})
    if user["role"] == "admin":
        logger.debug("管理员直接访问知识库: kb_id=%s", kb_id)
        return kb
    perm = auth.check_kb_permission(user["user_id"], kb_id)
    if not perm:
        logger.debug("用户 %s 无权访问知识库 %s", user["user_id"], kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在或无权访问"})
    logger.debug("用户 %s 有权访问知识库 %s", user["user_id"], kb_id)
    return kb


@router.get("/kb")
def list_knowledge_bases(
    keyword: str = None,
    page: int = 1,
    page_size: int = 10,
    user: dict = Depends(auth.get_current_user),
):
    logger.debug("查询知识库列表: keyword=%s, page=%s, page_size=%s, user=%s",
                 keyword, page, page_size, user["user_id"])
    result = database.list_kbs(page=page, page_size=page_size, keyword=keyword)
    if user["role"] == "admin":
        logger.debug("管理员获取全部知识库: 总数=%s", result.get("total", 0))
        return {"code": 0, "message": "ok", "data": result}
    owned_ids = auth.get_user_owned_kb_ids(user["user_id"])
    logger.debug("用户 %s 拥有的知识库 ID: %s", user["user_id"], owned_ids)
    items = [kb for kb in result["items"] if kb["kb_id"] in owned_ids]
    result["items"] = items
    result["total"] = len(items)
    logger.debug("过滤后知识库数量: %s", len(items))
    return {"code": 0, "message": "ok", "data": result}


@router.get("/kb/{kb_id}")
def get_knowledge_base(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("获取知识库详情: kb_id=%s, user=%s", kb_id, user["user_id"])
    kb = _ensure_kb_access(kb_id, user)
    return {"code": 0, "message": "ok", "data": kb}


@router.put("/kb/{kb_id}")
def update_knowledge_base(kb_id: str, payload: KnowledgeBaseUpdateRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("更新知识库: kb_id=%s, name=%s, user=%s", kb_id, payload.name, user["user_id"])
    _ensure_kb_access(kb_id, user)
    kb = database.update_kb(kb_id, name=payload.name, description=payload.description)
    if kb is None:
        logger.warning("知识库名称冲突: %s", payload.name)
        raise HTTPException(
            status_code=409,
            detail={"code": 40901, "message": f"知识库名称 '{payload.name}' 已存在"},
        )
    logger.info("知识库更新成功: kb_id=%s, name=%s", kb_id, payload.name)
    return {"code": 0, "message": "ok", "data": kb}


@router.post("/kb")
def create_knowledge_base(payload: KnowledgeBaseCreateRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("创建知识库: name=%s, chunk_size=%s, chunk_overlap=%s, user=%s",
                payload.name, payload.chunk_size, payload.chunk_overlap, user["user_id"])
    kb = database.create_kb(
        name=payload.name,
        description=payload.description or "",
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    if kb is None:
        logger.warning("知识库创建失败，名称已存在: %s", payload.name)
        raise HTTPException(
            status_code=409,
            detail={"code": 40901, "message": f"知识库名称 '{payload.name}' 已存在"},
        )
    auth.bind_kb_to_user(user["user_id"], kb["kb_id"])
    logger.info("知识库创建成功: kb_id=%s, name=%s", kb["kb_id"], payload.name)
    return {"code": 0, "message": "ok", "data": kb}


@router.delete("/kb/{kb_id}")
def delete_knowledge_base(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("删除知识库: kb_id=%s, user=%s", kb_id, user["user_id"])
    deleted = database.delete_kb(kb_id)
    if not deleted:
        logger.warning("知识库删除失败，不存在: %s", kb_id)
        raise HTTPException(
            status_code=404,
            detail={"code": 40401, "message": "知识库不存在"},
        )
    try:
        milvus_ops.delete_vectors_for_kb(kb_id)
        milvus_ops.delete_index_question_vectors_for_kb(kb_id)
        logger.debug("Milvus 向量删除成功: kb_id=%s", kb_id)
    except Exception as exc:
        logger.warning("删除 Milvus 向量失败: %s", exc)
    logger.info("知识库删除成功: kb_id=%s", kb_id)
    return {"code": 0, "message": "ok", "data": {"kb_id": kb_id, "deleted": True}}


@router.post("/kb/{kb_id}/recall-test")
def recall_test(kb_id: str, payload: RecallTestRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("召回测试: kb_id=%s, query=%s, mode=%s", kb_id, payload.query, payload.retrieval_mode)
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: %s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    mode = payload.retrieval_mode.strip().lower()
    if mode not in {"dense_only", "sparse_only", "hybrid"}:
        logger.warning("无效的检索模式: %s", payload.retrieval_mode)
        raise HTTPException(
            status_code=400,
            detail="retrieval_mode 仅支持 dense_only / sparse_only / hybrid",
        )

    try:
        result = rag_pipeline.recall_test(
            kb_id=kb_id,
            query=payload.query,
            retrieval_mode=mode,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            dense_weight=payload.dense_weight,
            sparse_weight=payload.sparse_weight,
            min_score=payload.min_score,
            enable_rerank=payload.enable_rerank,
            debug=payload.debug,
        )
    except Exception as exc:
        logger.error("召回测试失败: kb_id=%s, query=%s", kb_id, payload.query, exc_info=True)
        raise HTTPException(status_code=500, detail=f"召回测试失败: {exc}")

    logger.info("召回测试完成: kb_id=%s, hits=%s", kb_id, len(result.get("hits", [])))
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "kb_id": kb_id,
            "query": payload.query,
            **result,
        },
    }
