import time
import logging
from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("rag.middleware")


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """全局异常处理：捕获未处理异常，统一返回标准错误格式。"""

    async def dispatch(self, request: Request, call_next):
        try:
            response = await call_next(request)
            return response
        except Exception as exc:
            logger.exception("未处理异常: %s", exc)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"code": 50000, "message": f"服务器内部错误: {type(exc).__name__}: {str(exc)[:200]}"},
            )


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """请求日志：记录每个请求的方法、路径、状态码和耗时。"""

    async def dispatch(self, request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        duration_ms = (time.time() - start) * 1000
        logger.info("%s %s → %d (%.1fms)", request.method, request.url.path, response.status_code, duration_ms)
        return response
