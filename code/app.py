"""
FastAPI 应用入口。

路由模块按业务域拆分：
  - kb_routes.py      知识库 CRUD + 召回测试（4个端点）
  - document_routes.py 文档上传/删除/预览（5个端点）
  - qa_routes.py      RAG 问答 + 反馈（4个端点）
  - chat_routes.py    对话会话管理（6个端点）
  - index_routes.py   索引问题 CRUD + 检索 + 构建（11个端点）
  - task_routes.py    上传任务 + 索引构建任务（4个端点）
"""
import logging

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from config import FRONTEND_DIR
from routes import (
    kb_router, document_router, qa_router,
    chat_router, index_router, task_router,
)
import auth
import database
import milvus_ops
from routes import qa_stream_routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)



app = FastAPI(
    title="RAG 知识库系统",
    description="企业级 RAG 知识库问答系统",
    version="0.13.0",
)

app.include_router(kb_router)
app.include_router(document_router)
app.include_router(qa_router)
app.include_router(chat_router)
app.include_router(index_router)
app.include_router(task_router)
app.include_router(auth.router)
app.include_router(qa_stream_routes.router)

app.mount("/ui", StaticFiles(directory=str(FRONTEND_DIR)), name="ui")


@app.get("/")
def root():
    return RedirectResponse(url="/ui/kb.html")


@app.on_event("startup")
def on_startup():
    database.init_db()
    auth.init_auth_tables()
    auth.ensure_default_admin()
    milvus_ops.ensure_collection()
    milvus_ops.ensure_index_question_collection()
    database.cleanup_stale_tasks()
