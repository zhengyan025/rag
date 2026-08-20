"""
流式问答路由：SSE、WebSocket、HTTP Chunked 三种方案。

共享 rag_stream 模块的检索和生成逻辑。

方案 A: POST /api/qa/stream/sse    — Server-Sent Events（业界主流）
方案 B: WS   /api/qa/stream/ws     — WebSocket（全双工）
方案 C: POST /api/qa/stream/http   — HTTP Chunked / NDJSON（最简单）
"""
import asyncio
import json
import logging
import threading

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from models import QueryRequest
import auth
from rag_stream import prepare_context, stream_tokens_generator

logger = logging.getLogger("rag.routes.qa_stream")

router = APIRouter(prefix="/api/qa/stream", tags=["qa-stream"])


# ── 方案 C：HTTP Chunked（NDJSON）───────────────────────────────

@router.post("/http")
def stream_http(payload: QueryRequest, user: dict = Depends(auth.get_current_user)):
    """
    方案 C：HTTP Chunked Transfer，NDJSON 格式。

    最简单的流式方案——每行一个 JSON，用 \\n 分隔。
    前端用 fetch + ReadableStream + TextDecoder 逐行解析。
    """
    ctx = prepare_context(payload.kb_id, payload.question, payload.session_id)

    if ctx["no_results"]:
        return {"code": 0, "message": "ok", "data": {
            "answer": "未检索到相关内容，请先上传文档到知识库。",
            "citations": [], "session_id": ctx["session_id"],
        }}

    session_id = ctx["session_id"]
    citations = ctx["citations"]

    def ndjson_generator():
        # 事件 1：发送引用
        yield json.dumps({"event": "citations", "data": {"citations": citations}},
                         ensure_ascii=False) + "\n"
        # 事件 2~N：逐 token
        for evt in stream_tokens_generator(ctx["messages"], session_id, citations):
            yield json.dumps(evt, ensure_ascii=False) + "\n"

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no"},
    )


# ── 方案 A：SSE（Server-Sent Events）───────────────────────────

@router.post("/sse")
def stream_sse(payload: QueryRequest, user: dict = Depends(auth.get_current_user)):
    """
    方案 A：SSE (Server-Sent Events) 流式问答。

    SSE 是 HTTP/1.1 标准的服务端推送协议。
    使用 sse-starlette 库自动处理 SSE 格式化（event: / data: 前缀）。
    前端用 fetch + ReadableStream 消费（也可用 EventSource，但不支持 POST）。
    """
    from sse_starlette.sse import EventSourceResponse

    ctx = prepare_context(payload.kb_id, payload.question, payload.session_id)

    if ctx["no_results"]:
        return {"code": 0, "message": "ok", "data": {
            "answer": "未检索到相关内容，请先上传文档到知识库。",
            "citations": [], "session_id": ctx["session_id"],
        }}

    session_id = ctx["session_id"]
    citations = ctx["citations"]

    def event_generator():
        # 事件 1：发送引用
        yield {
            "event": "citations",
            "data": json.dumps({"citations": citations}, ensure_ascii=False),
        }
        # 事件 2~N：逐 token
        for evt in stream_tokens_generator(ctx["messages"], session_id, citations):
            yield {
                "event": evt["event"],
                "data": json.dumps(evt["data"], ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


# ── 方案 B：WebSocket ──────────────────────────────────────────

# ── 方案 B：WebSocket ──────────────────────────────────────────

@router.websocket("/ws")
async def stream_ws(websocket: WebSocket):
    """
    方案 B：WebSocket 流式问答。

    WebSocket 是全双工协议——客户端可以随时发新问题，
    服务端可以随时推送 token。适合需要双向交互的场景。

    认证方式：WebSocket 无法使用 HTTP Depends，从 Cookie 或消息体中手动验证。

    ⚠️ 关键设计：stream_tokens_generator 是同步生成器，
    直接在 async def 中迭代会阻塞事件循环（所有 token 一次性涌出）。
    解决方案：用后台线程运行生成器，通过 asyncio.Queue 桥接到异步 WebSocket。
    """
    await websocket.accept()

    try:
        # 接收客户端消息
        raw = await websocket.receive_text()
        request = json.loads(raw)

        # 手动认证：从消息中取 token，或从 Cookie 验证
        user = _verify_ws_user(websocket, request)
        if not user:
            await websocket.send_json({"event": "error", "data": {"message": "未认证"}})
            await websocket.close()
            return

        question = request.get("question", "").strip()
        kb_id = request.get("kb_id", "").strip()
        session_id = request.get("session_id")

        if not question or not kb_id:
            await websocket.send_json({"event": "error", "data": {"message": "缺少 question 或 kb_id"}})
            await websocket.close()
            return

        # 检查知识库权限
        from routes.kb_routes import _ensure_kb_access
        try:
            _ensure_kb_access(kb_id, user)
        except Exception as exc:
            await websocket.send_json({"event": "error", "data": {"message": str(exc)}})
            await websocket.close()
            return

        # 执行检索（同步，但在 WS 握手后只需做一次，可接受）
        ctx = prepare_context(kb_id, question, session_id)

        if ctx["no_results"]:
            await websocket.send_json({
                "event": "done",
                "data": {
                    "answer": "未检索到相关内容，请先上传文档到知识库。",
                    "session_id": ctx["session_id"],
                },
            })
            await websocket.close()
            return

        # 发送引用
        await websocket.send_json({
            "event": "citations",
            "data": {"citations": ctx["citations"]},
        })

        # ── 核心：后台线程 + asyncio.Queue 桥接 ──
        # 问题：async def 中直接 for evt in sync_generator() 会阻塞事件循环
        #       导致所有 token 生成完才一次性发送（用户看到"瞬间涌出"）
        # 方案：线程运行同步生成器 → asyncio.Queue → async WS 逐个发送
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _run_stream_in_thread():
            """后台线程：运行同步生成器，将事件放入队列。"""
            try:
                for evt in stream_tokens_generator(ctx["messages"], ctx["session_id"], ctx["citations"]):
                    asyncio.run_coroutine_threadsafe(queue.put(evt), loop)
            except Exception as exc:
                asyncio.run_coroutine_threadsafe(
                    queue.put({"event": "error", "data": {"message": str(exc)}}), loop
                )
            finally:
                # None 作为结束信号
                asyncio.run_coroutine_threadsafe(queue.put(None), loop)

        thread = threading.Thread(target=_run_stream_in_thread, daemon=True)
        thread.start()

        # 异步消费队列，逐 token 推送
        while True:
            evt = await queue.get()
            if evt is None:
                break
            await websocket.send_json(evt)

        await websocket.close()
        thread.join(timeout=5)

    except WebSocketDisconnect:
        logger.info("WebSocket 客户端断开连接")
    except Exception as exc:
        logger.warning("WebSocket 异常: %s", exc)
        try:
            await websocket.send_json({"event": "error", "data": {"message": str(exc)}})
        except Exception:
            pass


def _verify_ws_user(websocket: WebSocket, request: dict) -> dict | None:
    """
    WebSocket 认证：尝试从 Cookie 验证用户身份。

    优先从 WebSocket 的 Cookie 中读取 session（与 HTTP 端点一致），
    其次从消息体的 token 字段验证。
    """
    # 方式 1：从 Cookie 验证
    cookie_val = websocket.cookies.get("rag_session")
    if cookie_val:
        user_id = auth._verify_session_cookie(cookie_val)
        if user_id:
            return auth.get_user_by_id(user_id)

    # 方式 2：从消息体的 token 字段验证（X-API-Key）
    api_key = request.get("token")
    if api_key:
        return auth.get_user_by_api_key(api_key)

    return None