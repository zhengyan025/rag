# RAG 知识库问答系统

## 项目概述

基于 FastAPI 构建的企业级 RAG（Retrieval-Augmented Generation）知识库问答系统，支持文档上传、智能分块、混合检索、Rerank 精排、索引问题增强和大模型问答。系统提供完整的 Web 前端界面，开箱即用。

## 核心架构

```
用户 → FastAPI API → 文档解析/分块 → BGE Embedding → Milvus 混合检索 → Rerank 精排 → LLM 生成回答
                                         ↓
                                    Celery 异步任务队列
```

## 技术栈

| 层级 | 技术选型 |
|------|---------|
| Web 框架 | FastAPI + Uvicorn |
| 向量数据库 | Milvus（HNSW + SPARSE_INVERTED_INDEX） |
| 关系数据库 | SQLite |
| Embedding | BGE-M3（Dense 1024维 + Sparse） |
| Rerank | BGE-Rerank 精排 |
| LLM | Qwen3-32B（通过 OpenAI 兼容 API） |
| 异步任务 | Celery + Redis |
| 认证 | Cookie Session + API Key（bcrypt 加密） |
| 前端 | 原生 HTML/JS |

## 功能模块

### 1. 知识库管理
- 知识库 CRUD，支持自定义分块参数（chunk_size / chunk_overlap）
- 用户-知识库权限绑定，admin 可访问全部资源
- 自动统计文档数和分块数

### 2. 文档处理
- 支持 PDF / DOCX / TXT / MD 四种格式
- 基于 pypdf / python-docx 解析，RecursiveCharacterTextSplitter 智能分块
- 文档预览分块、手动构建索引
- Celery 异步处理上传任务，支持进度追踪和失败重试

### 3. 混合检索（核心）
- **Dense 检索**：BGE-M3 生成 1024 维向量，Milvus HNSW + COSINE 检索
- **Sparse 检索**：BGE-M3 生成稀疏向量，Milvus SPARSE_INVERTED_INDEX + IP 检索
- **Hybrid 检索**：两路结果归一化后加权融合
- 三种模式可切换：`dense_only` / `sparse_only` / `hybrid`

### 4. Rerank 精排
- BGE-Rerank 对候选集二次排序
- 可通过 `pipeline_config.json` 配置是否启用

### 5. 索引问题增强
- 为知识库创建索引问题（手动 / AI 自动生成）
- 将索引问题向量化存入独立 Milvus 集合
- 检索时同时搜索索引问题，匹配到的问题可提升关联 chunk 的排名
- 支持索引问题与 chunk 的绑定/解绑管理

### 6. RAG 问答
- 检索结果拼接为上下文，传入 LLM 生成回答
- 多轮对话支持（最近 N 轮历史注入）
- 会话管理（创建/重命名/删除/清空）
- 引用来源溯源（citations）
- 流式问答（SSE）

### 7. 用户认证
- Cookie Session + API Key 双重认证
- bcrypt 密码哈希，HMAC-SHA256 Cookie 签名防伪造
- 角色：admin / user，知识库级别权限控制
- 内置 admin 账户（默认密码 123456）

## API 端点一览

| 模块 | 端点 | 说明 |
|------|------|------|
| 认证 | `POST /api/auth/login` | 登录 |
| 认证 | `POST /api/auth/register` | 注册 |
| 知识库 | `POST /api/kb` | 创建知识库 |
| 知识库 | `GET /api/kb` | 查询知识库列表 |
| 知识库 | `POST /api/kb/{kb_id}/recall-test` | 召回测试 |
| 文档 | `POST /api/documents/upload` | 上传文档 |
| 文档 | `POST /api/documents/{doc_id}/index` | 手动构建索引 |
| 问答 | `POST /api/qa/query` | RAG 问答 |
| 问答 | `POST /api/qa/query/stream` | 流式问答 |
| 任务 | `GET /api/upload-tasks/{task_id}` | 查询任务状态 |

## 数据库设计

SQLite 共 7 张核心表：

- `knowledge_bases` — 知识库元信息
- `kb_documents` — 文档记录
- `kb_chunks` — 文本分块
- `chat_sessions` / `chat_messages` — 对话会话与消息
- `kb_index_questions` / `kb_index_question_links` — 索引问题及绑定关系
- `upload_tasks` — 异步上传任务
- `users` / `user_kbs` — 用户认证与权限

## Milvus 集合设计

**主集合** `rag_hybrid`（Hybrid 检索）：

| 字段 | 类型 | 说明 |
|------|------|------|
| pk | VARCHAR(64) | 主键，格式 `{doc_id}_{chunk_index}` |
| kb_id | VARCHAR(64) | 知识库 ID |
| source | VARCHAR(255) | 文件名 |
| chunk_index | INT64 | 分块序号 |
| text | VARCHAR(65535) | 分块文本 |
| dense | FLOAT_VECTOR(1024) | Dense 向量（HNSW + COSINE） |
| sparse | SPARSE_FLOAT_VECTOR | Sparse 向量（SPARSE_INVERTED_INDEX + IP） |

**索引问题集合** `rag_index_questions`（Dense 检索）：

| 字段 | 类型 | 说明 |
|------|------|------|
| pk | VARCHAR(64) | 索引问题 ID |
| kb_id | VARCHAR(64) | 知识库 ID |
| question | VARCHAR(500) | 索引问题文本 |
| dense | FLOAT_VECTOR(1024) | Dense 向量（HNSW + COSINE） |

## 异步任务状态机

```
uploaded → parsing → indexing → completed
                       ↘ failed（回滚已插入数据）
```

- 每个 chunk 向量生成最多重试 3 次
- 全有或全无：任何 chunk 失败 → 回滚全部已插入向量
- Worker 崩溃保护：Celery soft/hard time_limit
- 启动时自动清理超过 30 分钟的僵尸任务

## 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 FastAPI 服务
python app.py

# 启动 Celery Worker（Windows）
celery -A tasks.celery_app worker -Q upload_queue -l info -P gevent -c 3

# 访问 http://127.0.0.1:8013
```

## 配置说明

所有配置通过环境变量读取，`.env` 文件提供默认值：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| MILVUS_HOST | 192.168.99.164 | Milvus 地址 |
| MILVUS_PORT | 19530 | Milvus 端口 |
| BGE_URL | http://1.194.201.134:50183 | BGE Embedding 服务 |
| LLM_API_URL | http://1.194.201.134:50178/v1 | LLM API 地址 |
| LLM_MODEL_NAME | Qwen3-32B-FP8 | LLM 模型名 |
| APP_PORT | 8013 | 服务端口 |
| CELERY_BROKER_URL | redis://192.168.99.164:6379/0 | Celery Broker |

