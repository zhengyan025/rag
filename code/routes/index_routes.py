import re
import logging

from fastapi import APIRouter, HTTPException, Depends

from models import (
    IndexQuestionCreateRequest, IndexQuestionUpdateRequest,
    IndexQuestionLinkRequest, IndexRetrieveRequest, UnlinkRequest, IndexBuildRequest
)
import database
import embedding
import milvus_ops
import rag_pipeline
import auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


@router.post("/kb/{kb_id}/index-questions")
def create_index_question(kb_id: str, payload: IndexQuestionCreateRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("创建索引问题: kb_id=%s, question=%s", kb_id, payload.question[:50])
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    question_text = payload.question.strip()
    item = database.create_index_question(kb_id, question_text, source="manual")

    try:
        emb = embedding.bge_model.embed(question_text)
        dense_vec = embedding.get_dense_vector(emb)
        milvus_ops.upsert_index_question_vector(item["index_id"], kb_id, question_text, dense_vec)
        logger.debug("索引问题向量写入 Milvus: index_id=%s", item["index_id"])
    except Exception as exc:
        logger.warning("索引问题向量写入 Milvus 失败: %s", exc)

    logger.info("索引问题创建成功: index_id=%s", item["index_id"])
    return {"code": 0, "message": "ok", "data": item}


@router.put("/kb/{kb_id}/index-questions/{index_id}")
def update_index_question(kb_id: str, index_id: str, payload: IndexQuestionUpdateRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("更新索引问题: kb_id=%s, index_id=%s", kb_id, index_id)
    iq = database.get_index_question(index_id)
    if iq is None or iq["kb_id"] != kb_id:
        logger.debug("索引问题不存在或归属不匹配: index_id=%s, kb_id=%s", index_id, kb_id)
        raise HTTPException(status_code=404, detail="索引问题不存在")

    question_text = payload.question.strip()
    ok = database.update_index_question(index_id, question_text)
    if not ok:
        logger.warning("索引问题更新失败: index_id=%s", index_id)
        raise HTTPException(status_code=500, detail="更新失败")

    try:
        emb = embedding.bge_model.embed(question_text)
        dense_vec = embedding.get_dense_vector(emb)
        milvus_ops.upsert_index_question_vector(index_id, kb_id, question_text, dense_vec)
        logger.debug("索引问题向量更新 Milvus: index_id=%s", index_id)
    except Exception as exc:
        logger.warning("索引问题向量更新 Milvus 失败: %s", exc)

    logger.info("索引问题更新成功: index_id=%s", index_id)
    return {"code": 0, "message": "ok", "data": {"index_id": index_id, "question": question_text}}


@router.delete("/kb/{kb_id}/index-questions/{index_id}")
def delete_index_question(kb_id: str, index_id: str, user: dict = Depends(auth.get_current_user)):
    logger.info("删除索引问题: kb_id=%s, index_id=%s", kb_id, index_id)
    iq = database.get_index_question(index_id)
    if iq is None or iq["kb_id"] != kb_id:
        logger.debug("索引问题不存在或归属不匹配: index_id=%s, kb_id=%s", index_id, kb_id)
        raise HTTPException(status_code=404, detail="索引问题不存在")

    ok = database.delete_index_question(index_id)
    if not ok:
        logger.warning("索引问题删除失败: index_id=%s", index_id)
        raise HTTPException(status_code=500, detail="删除失败")

    try:
        milvus_ops.delete_index_question_vector(index_id)
        logger.debug("索引问题向量删除: index_id=%s", index_id)
    except Exception as exc:
        logger.warning("删除索引问题向量失败: %s", exc)

    logger.info("索引问题删除成功: index_id=%s", index_id)
    return {"code": 0, "message": "ok", "data": {"index_id": index_id, "deleted": True}}


@router.get("/kb/{kb_id}/index-questions")
def list_index_questions(kb_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询索引问题列表: kb_id=%s, user=%s", kb_id, user["user_id"])
    items = database.list_index_questions(kb_id)
    logger.debug("获取索引问题数量: %s", len(items))
    return {"code": 0, "message": "ok", "data": {"items": items}}


@router.post("/kb/{kb_id}/index-questions/{index_id}/links")
def bind_index_links(kb_id: str, index_id: str, payload: IndexQuestionLinkRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("绑定索引问题链接: kb_id=%s, index_id=%s, links=%s", kb_id, index_id, len(payload.items))
    iq = database.get_index_question(index_id)
    if iq is None or iq["kb_id"] != kb_id:
        logger.debug("索引问题不存在或归属不匹配: index_id=%s, kb_id=%s", index_id, kb_id)
        raise HTTPException(status_code=404, detail="索引问题不存在")

    items = [item.model_dump() for item in payload.items]
    written = database.add_index_links(index_id, kb_id, items)
    logger.info("索引问题链接绑定成功: index_id=%s, 写入数量=%s", index_id, written)
    return {"code": 0, "message": "ok", "data": {"index_id": index_id, "written": written}}


@router.delete("/kb/{kb_id}/index-questions/{index_id}/links")
def remove_index_link(kb_id: str, index_id: str, payload: UnlinkRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("解除索引问题链接: kb_id=%s, index_id=%s, chunk_id=%s", kb_id, index_id, payload.chunk_id)
    iq = database.get_index_question(index_id)
    if iq is None or iq["kb_id"] != kb_id:
        logger.debug("索引问题不存在或归属不匹配: index_id=%s, kb_id=%s", index_id, kb_id)
        raise HTTPException(status_code=404, detail="索引问题不存在")

    ok = database.remove_index_link(index_id, payload.chunk_id)
    if not ok:
        logger.debug("绑定关系不存在: index_id=%s, chunk_id=%s", index_id, payload.chunk_id)
        raise HTTPException(status_code=404, detail="绑定关系不存在")

    logger.info("索引问题链接解除成功: index_id=%s", index_id)
    return {"code": 0, "message": "ok", "data": {"index_id": index_id, "unlinked": True}}


@router.get("/kb/{kb_id}/index-questions/{index_id}/links")
def get_index_links(kb_id: str, index_id: str, user: dict = Depends(auth.get_current_user)):
    logger.debug("查询索引问题链接: kb_id=%s, index_id=%s", kb_id, index_id)
    iq = database.get_index_question(index_id)
    if iq is None or iq["kb_id"] != kb_id:
        logger.debug("索引问题不存在或归属不匹配: index_id=%s, kb_id=%s", index_id, kb_id)
        raise HTTPException(status_code=404, detail="索引问题不存在")

    links = database.get_index_links(index_id)
    logger.debug("获取索引问题链接数量: %s", len(links))
    return {"code": 0, "message": "ok", "data": {"index_id": index_id, "question": iq["question"], "items": links}}


@router.get("/kb/{kb_id}/index-chunk-candidates")
def get_chunk_candidates(
    kb_id: str,
    index_id: str | None = None,
    link_filter: str = "all",
    file_name: str | None = None,
    keyword: str | None = None,
    user: dict = Depends(auth.get_current_user),
):
    logger.debug("查询 chunk 候选: kb_id=%s, index_id=%s, link_filter=%s, file_name=%s, keyword=%s",
                 kb_id, index_id, link_filter, file_name, keyword)
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    chunks = database.get_chunks_for_index(
        kb_id, index_id=index_id, link_filter=link_filter,
        file_name=file_name, keyword=keyword,
    )
    logger.debug("获取 chunk 候选数量: %s", len(chunks))
    return {"code": 0, "message": "ok", "data": {"items": chunks}}


@router.post("/kb/{kb_id}/index-retrieve")
def index_retrieve(kb_id: str, payload: IndexRetrieveRequest, user: dict = Depends(auth.get_current_user)):
    logger.info("索引检索: kb_id=%s, query=%s, top_k=%s", kb_id, payload.query[:50], payload.top_k)
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    try:
        result = rag_pipeline.recall_with_index_questions(
            kb_id=kb_id,
            query=payload.query,
            top_k=payload.top_k,
        )
    except Exception as exc:
        logger.error("索引检索失败: kb_id=%s, query=%s", kb_id, payload.query[:50], exc_info=True)
        raise HTTPException(status_code=500, detail=f"索引检索失败: {exc}")

    logger.info("索引检索完成: kb_id=%s, hits=%s", kb_id, len(result.get("hits", [])))
    return {"code": 0, "message": "ok", "data": {"kb_id": kb_id, "query": payload.query, **result}}


@router.post("/kb/{kb_id}/index-questions/build")
def build_index_questions(kb_id: str, payload: IndexBuildRequest | None = None, user: dict = Depends(auth.get_current_user)):
    logger.info("自动构建索引问题: kb_id=%s", kb_id)
    kb = database.get_kb(kb_id)
    if kb is None:
        logger.debug("知识库不存在: kb_id=%s", kb_id)
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "知识库不存在"})

    chunks = database.get_chunks_for_index(kb_id)
    if not chunks:
        logger.debug("知识库中没有已索引的 chunk: kb_id=%s", kb_id)
        raise HTTPException(status_code=400, detail="知识库中没有已索引的 chunk")

    default_prompt = (
        "内容：{data}\n\n"
        "请总结上面的内容，并根据内容总结生成 3 个问题。\n"
        "回答要求：\n"
        "- 请只输出问题；\n"
        "- 请将每个问题放置<question></question>标签中。"
    )
    template = (payload and payload.prompt) or default_prompt
    logger.debug("使用提示词模板: %s", "自定义" if payload and payload.prompt else "默认")

    total = 0
    errors = 0
    total_chunks = len(chunks)

    for idx, chunk in enumerate(chunks):
        chunk_id = f"{chunk['doc_id']}_{chunk['chunk_index']}"
        logger.debug("处理 chunk [%s/%s]: chunk_id=%s", idx + 1, total_chunks, chunk_id)
        try:
            user_msg = template.replace("{data}", chunk["content"] or "")
            answer = embedding.llm_client.invoke([
                {"role": "user", "content": user_msg}
            ]).content

            questions = re.findall(r"<question>(.*?)</question>", answer, re.DOTALL)
            questions = [q.strip() for q in questions if q.strip()]
            logger.debug("解析到问题数量: %s", len(questions))

            if not questions:
                logger.debug("未匹配到 <question> 标签，尝试按行提取")
                for line in answer.splitlines():
                    line = line.strip()
                    if line.endswith("?") or line.endswith("？") or (len(line) > 10):
                        questions.append(line)
                    if len(questions) >= 3:
                        break

            for q in questions[:3]:
                item = database.create_index_question(kb_id, q, source="ai")
                try:
                    emb = embedding.bge_model.embed(q)
                    dense_vec = embedding.get_dense_vector(emb)
                    milvus_ops.upsert_index_question_vector(item["index_id"], kb_id, q, dense_vec)
                except Exception as exc:
                    logger.warning("索引问题向量写入 Milvus 失败: %s", exc)
                database.add_index_links(item["index_id"], kb_id, [{"chunk_id": chunk_id}])
                total += 1

        except Exception as exc:
            logger.warning("chunk %s 生成索引问题失败: %s", chunk_id, exc)
            errors += 1

    logger.info("索引问题自动构建完成: kb_id=%s, total=%s, errors=%s", kb_id, total, errors)
    return {"code": 0, "message": "ok", "data": {"kb_id": kb_id, "total": total, "errors": errors}}
