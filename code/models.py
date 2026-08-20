"""
Pydantic 请求/响应模型。
FastAPI 使用 Pydantic 自动校验请求参数——类型不对、缺少必填字段时
会自动返回 422 错误，不用我们手动写 if 判断。
"""
from pydantic import BaseModel, Field


class KnowledgeBaseCreateRequest(BaseModel):
    """创建知识库的请求体"""

    name: str = Field(..., min_length=1, max_length=100, description="知识库名称")
    description: str | None = Field(None, max_length=500, description="知识库描述")
    chunk_size: int = Field(800, ge=100, le=2000, description="分块字符数")
    chunk_overlap: int = Field(100, ge=0, le=1000, description="分块重叠字符数")


class KnowledgeBaseUpdateRequest(BaseModel):
    """修改知识库的请求体"""

    name: str | None = Field(None, min_length=1, max_length=100, description="知识库名称")
    description: str | None = Field(None, max_length=500, description="知识库描述")


class RecallTestRequest(BaseModel):
    """召回测试请求"""
    query: str = Field(..., min_length=1, description="查询文本")
    retrieval_mode: str = Field("hybrid", description="检索模式: dense_only / sparse_only / hybrid")
    top_k: int = Field(5, ge=1, le=20, description="返回结果数量")
    candidate_k: int = Field(20, ge=1, le=50, description="候选集数量")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="最低相似度阈值")
    dense_weight: float = Field(0.5, ge=0.0, le=1.0, description="Dense 向量权重")
    sparse_weight: float = Field(0.5, ge=0.0, le=1.0, description="Sparse 向量权重")
    enable_rerank: bool = Field(True, description="是否启用 Rerank 精排")
    enable_index: bool = Field(True, description="是否启用索引问题召回融合")
    debug: bool = Field(False, description="是否返回调试信息")


class QueryRequest(BaseModel):
    """RAG 问答请求"""
    question: str = Field(..., min_length=1, description="用户问题")
    kb_id: str = Field(..., min_length=1, description="知识库 ID")
    session_id: str | None = Field(None, description="会话 ID（不传则新建）")


class FeedbackRequest(BaseModel):
    """问答反馈请求"""
    answer_id: str = Field(..., description="回答 ID")
    score: int = Field(..., ge=1, le=5, description="评分 1-5")
    text: str | None = Field(None, description="反馈文字")


class RenameSessionRequest(BaseModel):
    """重命名会话请求"""

    title: str = Field(..., min_length=1, max_length=100, description="新标题")


# ── 索引问题请求模型 ──────────────────────────────────

class IndexQuestionCreateRequest(BaseModel):
    """创建索引问题"""
    question: str = Field(..., min_length=1, max_length=500, description="索引问题")


class IndexQuestionUpdateRequest(BaseModel):
    """修改索引问题"""
    question: str = Field(..., min_length=1, max_length=500, description="索引问题")


class IndexQuestionLinkItem(BaseModel):
    """索引问题绑定的单个 chunk"""
    chunk_id: str = Field(..., description="Chunk ID（格式: {doc_id}_{chunk_index}）")


class IndexQuestionLinkRequest(BaseModel):
    """批量绑定索引问题到 chunk"""
    items: list[IndexQuestionLinkItem] = Field(..., min_length=1, description="绑定的 chunk 列表")


class IndexRetrieveRequest(BaseModel):
    """索引检索请求"""
    query: str = Field(..., min_length=1, description="查询文本")
    top_k: int = Field(5, ge=1, le=20, description="返回结果数量")


class UnlinkRequest(BaseModel):
    """解除绑定请求"""
    chunk_id: str = Field(..., description="Chunk ID")


class IndexBuildRequest(BaseModel):
    """自动生成索引问题请求"""
    prompt: str | None = Field(None, max_length=2000, description="自定义 prompt 模板，{data} 会被替换为 chunk 内容")

# ── 认证请求模型 ─────────────────────────────────────

class UserRegisterRequest(BaseModel):
    """注册请求"""

    username: str = Field(..., min_length=1, max_length=32, description="用户名")
    password: str = Field(..., min_length=4, description="密码")
    display_name: str | None = Field(None, max_length=50, description="显示名称")


class UserLoginRequest(BaseModel):
    """登录请求"""

    username: str = Field(..., min_length=1, description="用户名")
    password: str = Field(..., min_length=1, description="密码")


class ChangePasswordRequest(BaseModel):
    """修改密码请求"""

    old_password: str = Field(..., min_length=1, description="旧密码")
    new_password: str = Field(..., min_length=4, description="新密码")

class CleanupRequest(BaseModel):
    """清理索引问题请求。"""
    mode: str = Field("orphan", description="清理模式: orphan（无关联）或 all（全部）")
