"""知识库问答路由（/api/chat）—— 前台服务员 2。

提供两种问答模式：
- POST /api/chat        ：普通 JSON 一次性返回（方便 Swagger 调试与脚本评测）
- POST /api/chat/stream ：标准 SSE 流式打字机返回（前端主用）
"""
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas import ChatRequest, ChatResponse
from app.services.rag_service import get_rag_service

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse, summary="普通一次性知识库问答")
def chat_once(request: ChatRequest):
    service = get_rag_service()
    return service.chat(request)


@router.post("/stream", summary="SSE 流式打字机知识库问答")
def chat_stream(request: ChatRequest):
    service = get_rag_service()
    return StreamingResponse(
        service.chat_stream_sse(request),
        media_type="text/event-stream",
        headers={
            # 禁止浏览器和代理缓存流式数据，保证每个字实时吐出
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
