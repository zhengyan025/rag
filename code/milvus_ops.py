"""
Milvus 向量数据库操作层：集合创建、向量写入（upsert）、向量删除。

统一使用 MilvusClient 新 API，避免与旧 ORM 风格 API 冲突导致连接卡死。
"""
from config import MILVUS_HOST, MILVUS_PORT, MILVUS_COLLECTION, BGE_DENSE_DIM, INDEX_QUESTION_COLLECTION


def get_milvus_client():
    """获取 Milvus 客户端连接。"""
    from pymilvus import MilvusClient
    uri = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
    return MilvusClient(uri=uri, db_name="default")


def ensure_collection() -> None:
    """确保 hybrid 集合存在，不存在则创建。"""
    from pymilvus import MilvusClient
    client = get_milvus_client()
    if client.has_collection(MILVUS_COLLECTION):
        return

    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("pk", MilvusClient.FieldType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("kb_id", MilvusClient.FieldType.VARCHAR, max_length=64)
    schema.add_field("source", MilvusClient.FieldType.VARCHAR, max_length=255)
    schema.add_field("chunk_index", MilvusClient.FieldType.INT64)
    schema.add_field("text", MilvusClient.FieldType.VARCHAR, max_length=65535)
    schema.add_field("dense", MilvusClient.FieldType.FLOAT_VECTOR, dim=BGE_DENSE_DIM)
    schema.add_field("sparse", MilvusClient.FieldType.SPARSE_FLOAT_VECTOR)

    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    index_params.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={"drop_ratio_build": 0.2},
    )

    client.create_collection(
        collection_name=MILVUS_COLLECTION,
        schema=schema,
        index_params=index_params,
    )


def upsert_vectors(rows: list[dict]) -> None:
    """批量写入向量到 Milvus。"""
    if not rows:
        return
    ensure_collection()
    client = get_milvus_client()
    batch_size = 32
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        client.upsert(collection_name=MILVUS_COLLECTION, data=batch)
    client.flush(collection_name=MILVUS_COLLECTION)


def delete_vectors_for_kb(kb_id: str) -> None:
    """删除某个知识库的所有向量。"""
    try:
        client = get_milvus_client()
        client.delete(collection_name=MILVUS_COLLECTION, filter=f'kb_id == "{kb_id}"')
    except Exception as exc:
        print(f"[WARNING] 删除向量失败: {exc}")


def delete_vectors_for_doc(kb_id: str, filename: str) -> None:
    """删除某个知识库下指定文件的所有向量。"""
    try:
        client = get_milvus_client()
        safe_filename = (filename or "").replace('"', '\\"')
        client.delete(collection_name=MILVUS_COLLECTION,
                      filter=f'kb_id == "{kb_id}" and source == "{safe_filename}"')
    except Exception as exc:
        print(f"[WARNING] 删除向量失败: {exc}")


def search_vectors(
    kb_id: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    retrieval_mode: str = "hybrid",
    top_k: int = 20,
) -> list[dict]:
    """
    在指定知识库内进行向量检索。

    参数:
        kb_id: 知识库 ID（用于过滤）
        dense_vec: dense 查询向量（1024 维）
        sparse_vec: sparse 查询向量（{维度索引: 权重值}）
        retrieval_mode: 检索模式 — "dense_only" / "sparse_only" / "hybrid"
        top_k: 返回结果数量

    返回:
        [{"pk": str, "source": str, "chunk_index": int, "text": str,
          "dense_score": float, "sparse_score": float}, ...]
    """
    client = get_milvus_client()

    filter_expr = f'kb_id == "{kb_id}"'
    output_fields = ["pk", "source", "chunk_index", "text"]

    dense_hits = []
    sparse_hits = []

    if retrieval_mode in {"dense_only", "hybrid"}:
        dense_results = client.search(
            collection_name=MILVUS_COLLECTION,
            data=[dense_vec],
            anns_field="dense",
            limit=top_k,
            filter=filter_expr,
            output_fields=output_fields,
            search_params={"metric_type": "COSINE", "params": {"ef": 128}},
        )
        dense_hits = dense_results[0]

    if retrieval_mode in {"sparse_only", "hybrid"}:
        sparse_results = client.search(
            collection_name=MILVUS_COLLECTION,
            data=[sparse_vec],
            anns_field="sparse",
            limit=top_k,
            filter=filter_expr,
            output_fields=output_fields,
            search_params={"metric_type": "IP", "params": {}},
        )
        sparse_hits = sparse_results[0]

    # 合并两路结果，以 pk 去重
    merged: dict[str, dict] = {}
    for h in dense_hits:
        pk = str(h["id"])
        merged[pk] = {
            "pk": pk,
            "source": h["entity"]["source"],
            "chunk_index": h["entity"]["chunk_index"],
            "text": h["entity"]["text"],
            "dense_score": float(h["distance"]),
            "sparse_score": 0.0,
        }
    for h in sparse_hits:
        pk = str(h["id"])
        if pk in merged:
            merged[pk]["sparse_score"] = float(h["distance"])
        else:
            merged[pk] = {
                "pk": pk,
                "source": h["entity"]["source"],
                "chunk_index": h["entity"]["chunk_index"],
                "text": h["entity"]["text"],
                "dense_score": 0.0,
                "sparse_score": float(h["distance"]),
            }

    return list(merged.values())


def ensure_index_question_collection() -> None:
    """确保索引问题集合存在，不存在则创建。仅使用 dense 向量（COSINE）。"""
    from pymilvus import MilvusClient
    client = get_milvus_client()
    if client.has_collection(INDEX_QUESTION_COLLECTION):
        return

    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("pk", MilvusClient.FieldType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("kb_id", MilvusClient.FieldType.VARCHAR, max_length=64)
    schema.add_field("question", MilvusClient.FieldType.VARCHAR, max_length=500)
    schema.add_field("dense", MilvusClient.FieldType.FLOAT_VECTOR, dim=BGE_DENSE_DIM)

    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )

    client.create_collection(
        collection_name=INDEX_QUESTION_COLLECTION,
        schema=schema,
        index_params=index_params,
    )


def upsert_index_question_vector(index_id: str, kb_id: str, question: str, dense_vec: list[float]) -> None:
    """将索引问题的向量写入 Milvus。"""
    ensure_index_question_collection()
    client = get_milvus_client()
    client.upsert(
        collection_name=INDEX_QUESTION_COLLECTION,
        data=[{
            "pk": index_id,
            "kb_id": kb_id,
            "question": question,
            "dense": dense_vec,
        }],
    )
    client.flush(collection_name=INDEX_QUESTION_COLLECTION)


def delete_index_question_vector(index_id: str) -> None:
    """删除索引问题在 Milvus 中的向量。"""
    try:
        client = get_milvus_client()
        client.delete(collection_name=INDEX_QUESTION_COLLECTION,
                      filter=f'pk == "{index_id}"')
    except Exception as exc:
        print(f"[WARNING] 删除索引问题向量失败: {exc}")


def delete_index_question_vectors_for_kb(kb_id: str) -> None:
    """删除某个知识库的所有索引问题向量。"""
    try:
        client = get_milvus_client()
        client.delete(collection_name=INDEX_QUESTION_COLLECTION,
                      filter=f'kb_id == "{kb_id}"')
    except Exception as exc:
        print(f"[WARNING] 删除索引问题向量失败: {exc}")


def search_index_questions(kb_id: str, dense_vec: list[float], top_k: int = 5) -> list[dict]:
    """
    在索引问题集合中进行向量检索。
    返回: [{"pk": str, "question": str, "score": float}, ...]
    score 为 COSINE 相似度（已转换为 similarity = 1 - distance）
    """
    client = get_milvus_client()

    filter_expr = f'kb_id == "{kb_id}"'
    output_fields = ["pk", "question"]

    hits = client.search(
        collection_name=INDEX_QUESTION_COLLECTION,
        data=[dense_vec],
        anns_field="dense",
        limit=top_k,
        filter=filter_expr,
        output_fields=output_fields,
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    )[0]

    results = []
    for h in hits:
        similarity = max(0.0, h["distance"])
        results.append({
            "pk": str(h["id"]),
            "question": h["entity"].get("question", ""),
            "score": similarity,
        })
    return results
