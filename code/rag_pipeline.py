"""
RAG 检索管道：混合检索 + 分数融合 + Rerank 精排。

核心流程：
  1. 将用户查询向量化（dense + sparse）
  2. 在 Milvus 中进行三路检索（dense_only / sparse_only / hybrid）
  3. 对原始分数进行归一化
  4. 加权融合（hybrid 模式）
  5. 可选 Rerank 精排
  6. 返回排序后的结果
"""
import json
import time

import database
import embedding
import milvus_ops
from config import PIPELINE_CONFIG_PATH
from langchain_core.messages import SystemMessage, HumanMessage

from database import get_index_links_batch


def _load_pipeline_config() -> dict:
    """加载 pipeline 配置文件，不存在则返回默认值。"""
    try:
        with open(PIPELINE_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "enable_rerank": True,
            "dense_weight": 0.5,
            "sparse_weight": 0.5,
            "retrieval_top_k": 5,
            "candidate_k": 20,
            "rerank_top_n": 20,
        }


# ── 分数归一化 ──────────────────────────────────────────

def _normalize_dense_score(raw_distance: float) -> float:
    """
    将 COSINE 距离转为相似度分数（0~1）。

    Milvus COSINE 返回的是 1 - cosine_similarity，所以：
        similarity = 1 - distance
    再 clamp 到 [0, 1] 防止浮点误差。
    """
    # return max(0.0, min(1.0, 1.0 - raw_distance))
    return max(0.0, min(1.0, raw_distance))


def _normalize_sparse_score(raw_ip: float) -> float:
    """
    将 IP 内积转为饱和归一化分数（0~1）。

    公式：score = x / (1 + x)
    IP 值越大，分数越接近 1；IP=0 时分数为 0。
    """
    x = max(0.0, raw_ip)
    return x / (1.0 + x)


# ── 核心检索函数 ──────────────────────────────────────────

def recall_test(
    kb_id: str,
    query: str,
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 20,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    min_score: float = 0.0,
    enable_rerank: bool = True,
    enable_index: bool = True,
    debug: bool = False,
) -> dict:

    """
    执行召回测试：检索 → 归一化 → 融合 → 可选 Rerank。

    参数:
        kb_id: 知识库 ID
        query: 用户查询文本
        retrieval_mode: "dense_only" / "sparse_only" / "hybrid"
        top_k: 最终返回结果数
        candidate_k: Milvus 检索候选集大小
        dense_weight: dense 分数权重（hybrid 模式有效）
        sparse_weight: sparse 分数权重（hybrid 模式有效）
        min_score: 最低分数阈值
        enable_rerank: 是否启用 Rerank 精排
        debug: 是否返回调试信息

    返回:
        {"items": [...], "total": int, "avg_similarity": float, "debug": dict}
    """
    config = _load_pipeline_config() # noqa
    start = time.time()

    # 根据检索模式调整权重
    if retrieval_mode == "dense_only":
        dense_weight, sparse_weight = 1.0, 0.0
    elif retrieval_mode == "sparse_only":
        dense_weight, sparse_weight = 0.0, 1.0

    # 1. 将查询文本向量化
    emb = embedding.bge_model.embed(query)
    dense_vec = embedding.get_dense_vector(emb)
    sparse_vec = embedding.get_sparse_vector(emb)

    # 2. Milvus 检索
    hits = milvus_ops.search_vectors(
        kb_id=kb_id,
        dense_vec=dense_vec,
        sparse_vec=sparse_vec,
        retrieval_mode=retrieval_mode,
        top_k=candidate_k,
    )

    # 3. 分数归一化 + 加权融合，构建 chunk_map（按 chunk_id 去重）
    chunk_map = {}
    for hit in hits:
        d_norm = _normalize_dense_score(hit["dense_score"])
        s_norm = _normalize_sparse_score(hit["sparse_score"])

        if retrieval_mode == "dense_only":
            fused = d_norm
        elif retrieval_mode == "sparse_only":
            fused = s_norm
        else:
            fused = dense_weight * d_norm + sparse_weight * s_norm

        chunk_id = hit["pk"]
        chunk_map[chunk_id] = {
            "chunk_id": chunk_id,
            "source": hit["source"],
            "chunk_index": hit["chunk_index"],
            "content": hit["text"],
            "dense_score": hit["dense_score"],
            "sparse_score": hit["sparse_score"],
            "dense_sim": d_norm,
            "sparse_sim": s_norm,
            "fused_score": fused,
            "final_score": fused,           # ★ 初始值等于 fused_score
            "hit_source": "chunk",          # ★ 标记来源
        }

    # 4. 索引问题检索（可选）：搜索匹配问题 → 获取绑定 chunk → 合并到 chunk_map
    index_hit_count = 0
    index_boost_count = 0
    if enable_index:
        try:
            index_hits = milvus_ops.search_index_questions(kb_id, dense_vec, top_k=candidate_k)
            # COSINE distance → similarity，过滤低分
            index_hits = [h for h in index_hits if (h["score"]) >= min_score]
            index_hit_count = len(index_hits)

            if index_hits:
                index_ids = [h["pk"] for h in index_hits]
                links = database.get_index_links_batch(index_ids)
                score_map = {h["pk"]: h["score"] for h in index_hits}

                for link in links:
                    if link["kb_id"] != kb_id:
                        continue
                    if not link.get("chunk_text"):
                        continue
                    chunk_id = link["chunk_id"]
                    index_sim = score_map.get(link["index_id"], 0.0)

                    if chunk_id not in chunk_map:
                        # 普通检索未命中的 chunk，由索引问题补充
                        index_boost_count += 1
                        chunk_map[chunk_id] = {
                            "chunk_id": chunk_id,
                            "source": link.get("source", ""),
                            "chunk_index": link.get("chunk_index", 0),
                            "content": link.get("chunk_text", ""),
                            "dense_score": None,
                            "sparse_score": None,
                            "dense_sim": None,
                            "sparse_sim": None,
                            "fused_score": index_sim,
                            "final_score": index_sim,      # ★ 初始值等于 fused_score
                            "hit_source": "index_question",
                        }
                    elif index_sim > chunk_map[chunk_id]["fused_score"]:
                        # 索引问题分数更高，替换
                        index_boost_count += 1
                        chunk_map[chunk_id]["fused_score"] = index_sim
                        chunk_map[chunk_id]["final_score"] = index_sim
                        chunk_map[chunk_id]["hit_source"] = "index_question"
        except Exception as exc:
            print(f"[WARNING] 索引问题检索失败，使用普通召回: {exc}")

    # ─── 5. 将 chunk_map 转换为 nodes 列表 ────────────────
    nodes = list(chunk_map.values())

    # ─── 6. Rerank 精排（可选） ───────────────────────────
    rerank_applied = False
    if enable_rerank and nodes:
        nodes, rerank_applied = _rerank_nodes(nodes, query)

    # ─── 7. 排序 ─────────────────────────────────────────
    nodes.sort(key=lambda x: x.get("final_score", x["fused_score"]), reverse=True)
    items = []

    for idx, node in enumerate(nodes[:top_k], start=1):
        # 使用 final_score 作为最终分数（如果 rerank 启用）
        final_score = node.get("final_score", node.get("fused_score", 0))
        if final_score < min_score:
            continue

        items.append({
            "rank": idx,
            "source": node["source"],
            "chunk_index": node["chunk_index"],
            "content": node["content"],
            "dense_score": round(node.get("dense_score") or 0, 6),
            "sparse_score": round(node.get("sparse_score") or 0, 6),
            "dense_sim": round(node.get("dense_sim") or 0, 4),
            "sparse_sim": round(node.get("sparse_sim") or 0, 4),
            "fused_score": round(node.get("fused_score", 0), 4),
            "final_score": round(final_score, 4),
            "rerank_score": round(node.get("rerank_score", 0), 4) if rerank_applied else None,
        })

    elapsed_ms = round((time.time() - start) * 1000, 2)
    sim_values = [x["final_score"] for x in items]
    avg_similarity = round(sum(sim_values) / len(sim_values), 4) if sim_values else 0.0

    debug_info = {}
    if debug:
        debug_info = {
            "pipeline": {
                "retrieval_mode": retrieval_mode,
                "enable_rerank": enable_rerank,
                "enable_index": enable_index,
                "rerank_applied": rerank_applied,
            },
            "config_snapshot": {
                "top_k": top_k,
                "candidate_k": candidate_k,
                "min_score": min_score,
                "dense_weight": dense_weight,
                "sparse_weight": sparse_weight,
            },
            "retrieval": {
                "milvus_chunk_hits": len(hits),
                "index_question_hits": index_hit_count,
                "index_boosted": index_boost_count,
                "after_merge": len(chunk_map),
                "after_filter": len(items),
            },
            "latency_ms": elapsed_ms,
        }


    return {
        "items": items,
        "total": len(items),
        "avg_similarity": avg_similarity,
        "debug": debug_info,
    }


# ── Rerank 精排 ──────────────────────────────────────────

def _rerank_nodes(nodes: list[dict], query: str) -> tuple[list[dict], bool]:
    """
    使用 BGE Rerank 对检索结果重新排序。

    参数:
        nodes: 检索结果列表
        query: 用户查询文本

    返回:
        (重排后的 nodes, 是否成功执行 rerank)
    """
    try:
        # 保存原始融合分数和索引问题分数
        for node in nodes:
            node["original_fused_score"] = node.get("fused_score", 0.0)
            # 如果来源是索引问题，额外保存索引问题分数
            if node.get("hit_source") == "index_question":
                node["index_score"] = node.get("fused_score", 0.0)

        contents = [n["content"] for n in nodes]
        rerank_results = embedding.bge_model.rerank(query, contents, top_k=len(nodes))

        if not rerank_results:
            return nodes, False

        # 将 rerank 分数写回 nodes
        for item in rerank_results:
            idx = item.get("index")
            if idx is not None and 0 <= idx < len(nodes):
                nodes[idx]["rerank_score"] = item.get("score", 0.0)
                nodes[idx]["fused_score"] = item.get("score", nodes[idx]["fused_score"])

        return nodes, True
    except Exception as exc:
        print(f"[WARNING] Rerank 失败，使用原始分数排序: {exc}")
        return nodes, False




def rag_query_stream(kb_id: str, question: str, session_id: str | None = None, context_turns: int = 3):
    """
    RAG 问答流式版本：检索 → 拼接上下文 → LLM 流式生成 → 保存消息。

    返回:
        生成器，依次 yield:
        - {"type": "citations", "data": list[dict]} - 引用来源
        - {"type": "token", "data": str} - 单个 token
        - {"type": "done", "data": {"answer": str, "session_id": str}} - 完成
    """
    import database
    from embedding import llm_client
    from langchain_core.messages import SystemMessage, HumanMessage

    session = database.ensure_session(session_id, kb_id)
    sid = session["id"]

    if session["title"] == "新对话":
        database.update_session_title(sid, question[:20])

    database.save_message(sid, "user", question)

    history = database.get_session_messages(sid)
    history = history[:-1] if history else []

    if context_turns > 0:
        max_messages = context_turns * 2
        history = history[-max_messages:] if len(history) > max_messages else history

    retrieval = recall_test(
        kb_id=kb_id,
        query=question,
        retrieval_mode="hybrid",
        top_k=5,
        candidate_k=20,
        enable_rerank=True,
    )

    items = retrieval["items"]
    if not items:
        msg = "未检索到相关内容，请先上传文档到知识库。"
        database.save_message(sid, "assistant", msg)
        yield {"type": "citations", "data": []}
        yield {"type": "token", "data": msg}
        yield {"type": "done", "data": {"answer": msg, "session_id": sid}}
        return

    context_parts = []
    citations = []

    for item in items:
        context_parts.append(f"[来源: {item['source']}, 块 #{item['chunk_index']}]\n{item['content']}")
        citations.append({
            "source": item["source"],
            "chunk_index": item["chunk_index"],
            "content": item["content"],
            "fused_score": item["fused_score"],
        })
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "你是企业知识库问答助手。请仅根据给定的检索内容回答，不能编造。"
        "回答应简洁、专业，必要时用要点列出。"
        "如果检索内容不足以回答，请说明信息不足。"
        "如果用户的问题是前文对话的延续（如'它还有什么特点'），请结合历史对话和检索内容综合回答。"
    )

    messages = [SystemMessage(content=system_prompt)]

    for msg in history:
        messages.append(HumanMessage(content=msg["content"]) if msg["role"] == "user"
                        else SystemMessage(content=msg["content"]))

    user_prompt = f"参考内容：\n{context}\n\n用户问题：{question}"
    messages.append(HumanMessage(content=user_prompt))

    yield {"type": "citations", "data": citations}

    full_answer = ""
    try:
        for chunk in llm_client.stream(messages):
            token = chunk.content or ""
            if token:
                full_answer += token
                yield {"type": "token", "data": token}
    except Exception as exc:
        error_msg = f"大模型调用失败: {exc}"
        full_answer = error_msg
        yield {"type": "token", "data": error_msg}

    database.save_message(sid, "assistant", full_answer, citations)

    yield {"type": "done", "data": {"answer": full_answer, "session_id": sid}}


def rag_query(kb_id: str, question: str, session_id: str | None = None, context_turns: int = 3) -> dict:
    """
    RAG 问答核心流程：检索 → 拼接上下文 → LLM 生成 → 保存消息。

    支持多轮上下文：将最近 N 轮对话历史作为上下文传给 LLM。

    参数:
        kb_id: 知识库 ID
        question: 用户问题
        session_id: 会话 ID（None 则新建）
        context_turns: 上下文轮数（默认 3，即最近 3 轮 user+assistant 对话）

    返回:
        {
            "answer": str,           # LLM 生成的回答
            "citations": list[dict],  # 引用来源
            "session_id": str,        # 会话 ID
        }
    """
    import database
    from embedding import llm_client
    from langchain_core.messages import SystemMessage, HumanMessage

    # 1. 获取或创建会话
    session = database.ensure_session(session_id, kb_id)
    sid = session["id"]

    # 2. 首次提问时自动设置会话标题
    if session["title"] == "新对话":
        database.update_session_title(sid, question[:20])

    # 3. 保存用户消息
    database.save_message(sid, "user", question)

    # 4. 加载最近对话历史（多轮上下文）
    history = database.get_session_messages(sid)
    # 去掉刚保存的最后一条（就是当前问题），只取之前的消息

    history = history[:-1] if history else [ ]

    # 只保留最近 N 轮（每轮 = 1 条 user + 1 条 assistant）
    if context_turns > 0:
        max_messages = context_turns * 2
        history = history[-max_messages:] if len(history) > max_messages else history

    # 5. 检索相关文档
    retrieval = recall_test(
        kb_id=kb_id,
        query=question,
        retrieval_mode="hybrid",
        top_k=5,
        candidate_k=20,
        enable_rerank=True,
    )

    items = retrieval["items"]
    if not items:
        msg = "未检索到相关内容，请先上传文档到知识库。"
        database.save_message(sid, "assistant", msg)

        return {"answer": msg, "citations": [ ], "session_id": sid}


    # 6. 拼接上下文 + 构建引用

    context_parts = [ ]


    citations = [ ]

    for item in items:
        context_parts.append(f"[来源: {item['source']}, 块 #{item['chunk_index']}]\n{item['content']}")
        citations.append({
            "source": item["source"],
            "chunk_index": item["chunk_index"],
            "content": item["content"],
            "fused_score": item["fused_score"],
        })
    context = "\n\n---\n\n".join(context_parts)

    # 7. 构建 LLM 消息列表（加入历史对话）
    system_prompt = (
        "你是企业知识库问答助手。请仅根据给定的检索内容回答，不能编造。"
        "回答应简洁、专业，必要时用要点列出。"
        "如果检索内容不足以回答，请说明信息不足。"
        "如果用户的问题是前文对话的延续（如'它还有什么特点'），请结合历史对话和检索内容综合回答。"
    )

    messages = [SystemMessage(content=system_prompt)]

    # 加入历史对话
    for msg in history:
        messages.append(HumanMessage(content=msg["content"]) if msg["role"] == "user"
                        else SystemMessage(content=msg["content"]))

    # 加入当前问题
    user_prompt = f"参考内容：\n{context}\n\n用户问题：{question}"
    messages.append(HumanMessage(content=user_prompt))

    # 8. 调用 LLM 生成回答
    try:
        response = llm_client.invoke(messages)
        answer = response.content.strip()
    except Exception as exc:
        answer = f"大模型调用失败: {exc}"

    # 9. 保存助手回答
    database.save_message(sid, "assistant", answer, citations)

    return {
        "answer": answer,
        "citations": citations,
        "session_id": sid,
    }


def recall_with_index_questions(kb_id: str, query: str, top_k: int = 5, min_score: float = 0.5) -> dict:
    """
    索引问题检索流程（Milvus 向量检索）：
    1. 将查询文本向量化
    2. 在 Milvus 索引问题集合中进行 COSINE 向量检索
    3. 获取匹配的索引问题绑定的 chunk
    4. 返回绑定的 chunk 内容

    返回:
        {"items": [...], "total": int, "matched_questions": int}
    """
    # 1. 将查询文本向量化
    emb = embedding.bge_model.embed(query)
    dense_vec = embedding.get_dense_vector(emb)

    # 2. 在 Milvus 中检索匹配的索引问题
    matched = milvus_ops.search_index_questions(kb_id, dense_vec, top_k=top_k * 3)
    # 过滤低分结果
    matched = [m for m in matched if m["score"] >= min_score]

    if not matched:

        return {"items": [ ], "total": 0, "matched_questions": 0}


    # 3. 获取匹配的索引问题 ID
    index_ids = [m["pk"] for m in matched]

    # 4. 获取绑定的 chunk
    links = database.get_index_links_batch(index_ids)

    # 5. 构建分数映射
    score_map = {m["pk"]: m["score"] for m in matched}

    # 6. 组装结果（去重）
    seen = set()

    items = [ ]

    for link in links:
        if link["kb_id"] != kb_id:
            continue
        key = f"{link['doc_id']}_{link['chunk_index']}"
        if key in seen:
            continue
        seen.add(key)

        items.append({
            "index_id": link["index_id"],
            "doc_id": link["doc_id"],
            "source": link["source"],
            "chunk_index": link["chunk_index"],
            "content": link["chunk_text"],
            "similarity": score_map.get(link["index_id"], 0.0),
            "hit_source": "index_question",
        })

    items.sort(key=lambda x: x["similarity"], reverse=True)
    return {
        "items": items[:top_k],
        "total": len(items[:top_k]),
        "matched_questions": len(index_ids),
    }
