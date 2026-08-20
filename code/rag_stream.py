"""
流式 RAG 管线：将检索与生成分离，支持逐 token 流式输出。

prepare_context() 执行检索阶段，stream_tokens_generator() 使用
llm_client.stream() 逐 token yield。
被 routes/qa_stream_routes.py 的三种流式端点共享调用。
"""
import json
import logging
from uuid import uuid4

from langchain_core.messages import SystemMessage, HumanMessage

import database
import rag_pipeline
from embedding import llm_client
from models import QueryRequest

logger = logging.getLogger("rag.stream")


def prepare_context(kb_id: str, question: str, session_id: str | None = None,
                    context_turns: int = 3) -> dict:
    """
    阶段一：同步执行检索，返回流式生成所需的所有上下文。

    与 rag_pipeline.rag_query() 前 6 步逻辑一致：
    1. 获取/创建会话
    2. 设置会话标题
    3. 保存用户消息
    4. 加载对话历史
    5. 检索相关文档
    6. 拼接上下文 + 构建引用

    返回:
        {
            "session_id": str,
            "messages": list,      # 构建好的 LLM messages 列表（含 system + history + user）
            "citations": list,     # 引用列表
            "context": str,        # 拼接好的上下文文本
        }
    """
    # 1. 获取或创建会话
    session = database.ensure_session(session_id, kb_id)
    sid = session["id"]

    # 2. 首次提问时自动设置标题
    if session["title"] == "新对话":
        database.update_session_title(sid, question[:20])

    # 3. 保存用户消息
    database.save_message(sid, "user", question)

    # 4. 加载对话历史
    history = database.get_session_messages(sid)
    history = history[:-1] if history else []
    if context_turns > 0:
        max_messages = context_turns * 2
        history = history[-max_messages:] if len(history) > max_messages else history

    # 5. 检索相关文档
    retrieval = rag_pipeline.recall_test(
        kb_id=kb_id,
        query=question,
        retrieval_mode="hybrid",
        top_k=5,
        candidate_k=20,
        enable_rerank=True,
    )

    items = retrieval["items"]

    # 无检索结果时返回特殊标记
    if not items:
        return {
            "session_id": sid,
            "messages": None,
            "citations": [],
            "context": "",
            "no_results": True,
        }

    # 6. 拼接上下文 + 构建引用
    context_parts = []
    citations = []
    for item in items:
        context_parts.append(
            f"[来源: {item['source']}, 块 #{item['chunk_index']}]\n{item['content']}"
        )
        citations.append({
            "source": item["source"],
            "chunk_index": item["chunk_index"],
            "content": item["content"],
            "fused_score": item["fused_score"],
        })
    context = "\n\n---\n\n".join(context_parts)

    # 7. 构建 LLM messages
    system_prompt = (
        "你是企业知识库问答助手。请仅根据给定的检索内容回答，不能编造。"
        "回答应简洁、专业，必要时用要点列出。"
        "如果检索内容不足以回答，请说明信息不足。"
        "如果用户的问题是前文对话的延续，请结合历史对话和检索内容综合回答。"
    )

    messages = [SystemMessage(content=system_prompt)]
    for msg in history:
        messages.append(
            HumanMessage(content=msg["content"]) if msg["role"] == "user"
            else SystemMessage(content=msg["content"])
        )

    user_prompt = f"参考内容：\n{context}\n\n用户问题：{question}"
    messages.append(HumanMessage(content=user_prompt))

    return {
        "session_id": sid,
        "messages": messages,
        "citations": citations,
        "context": context,
        "no_results": False,
    }


def stream_tokens_generator(
    messages: list,
    session_id: str,
    citations: list[dict],
):
    """
    阶段二：LLM 流式生成器，逐 token yield 字典。

    使用 llm_client.stream() 逐 token 产出。
    生成完成后自动保存消息到数据库。

    yield 格式:
        {"event": "token", "data": {"content": "..."}}  — 每个 token
        {"event": "done", "data": {"answer_id": "...", "session_id": "..."}}  — 完成
        {"event": "error", "data": {"message": "..."}}  — 错误

    调用方（三种路由）负责将 yield 的字典序列化为对应协议格式。
    """
    full_answer = ""
    try:
        for chunk in llm_client.stream(messages):
            token = chunk.content
            if token:
                full_answer += token
                yield {"event": "token", "data": {"content": token}}

        # 流式结束后保存完整回答
        database.save_message(session_id, "assistant", full_answer, citations)
        yield {
            "event": "done",
            "data": {"answer_id": str(uuid4()), "session_id": session_id},
        }
    except Exception as exc:
        logger.exception("流式生成异常: %s", exc)
        yield {"event": "error", "data": {"message": str(exc)}}
