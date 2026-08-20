"""
BGE Embedding 服务封装：生成 dense + sparse 向量，提供 rerank 精排。
"""
import base64
import pickle

import requests

from config import BGE_URL
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import BGE_URL, LLM_API_URL, LLM_MODEL_NAME, LLM_API_KEY, LLM_REQUEST_TIMEOUT


class BgeModel:
    """BGE Embedding 服务客户端。"""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def embed(self, text: str) -> dict:
        """
        调用 BGE 服务生成向量。
        返回: {"dense": list[float], "sparse": dict[int, float]}
        """
        url = f"{self.url}/api/emb/embedding"
        response = requests.post(url, json={"content": text}, timeout=30).json()
        data = response["data"]
        data["dense"] = pickle.loads(base64.b64decode(data["dense"].encode("utf-8")))
        data["sparse"] = pickle.loads(base64.b64decode(data["sparse"].encode("utf-8")))
        return data

    def rerank(self, query: str, contents: list[str], top_k: int = 20) -> list[dict]:
        """
        调用 BGE 服务对检索结果进行精排。

        参数:
            query: 用户查询文本
            contents: 候选文本列表
            top_k: 返回前 k 个结果

        返回:
            [{"index": int, "relevance_score": float, "text": str}, ...]
            按相关性分数降序排列
        """
        url = f"{self.url}/api/emb/rerank"
        response = requests.post(
            url, json={"query": query, "contents": contents, "top_k": top_k}, timeout=30
        )

        return response.json().get("data", [])


# 全局实例
bge_model = BgeModel(BGE_URL)


def get_dense_vector(embedding: dict) -> list[float]:
    """从 embed 结果中提取 dense 向量（1024 维）。"""
    return embedding["dense"][0]


def get_sparse_vector(embedding: dict) -> dict[int, float]:
    """从 embed 结果中提取 sparse 向量。"""
    return embedding["sparse"]


# ── LLM 客户端 ────────────────────────────────────────

llm_client = ChatOpenAI(
    base_url=LLM_API_URL,
    model=LLM_MODEL_NAME,
    # api_key=LLM_API_KEY,
    request_timeout=LLM_REQUEST_TIMEOUT,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
