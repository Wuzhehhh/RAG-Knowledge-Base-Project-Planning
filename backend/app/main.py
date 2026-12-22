r"""DocMind FastAPI 后端总入口。

启动命令（在项目根目录运行）：
    .\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --port 8000
启动后访问 Swagger 交互式文档：
    http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import docs, chat
from app.services.rag_service import get_rag_service

app = FastAPI(
    title="DocMind RAG API",
    description="可溯源企业级 RAG 知识库问答系统（纯 Python 核心 + 混合检索 + Rerank + SSE 流式输出）",
    version="1.0.0",
)

# 允许前端 Vue3 开发服务器跨域访问（CORS）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载业务路由
app.include_router(docs.router)
app.include_router(chat.router)


@app.get("/health", tags=["System"], summary="服务健康检查")
def health_check():
    service = get_rag_service()
    stats = service.list_documents()
    return {
        "status": "ok",
        "service": "DocMind RAG API",
        "total_docs": stats["total_docs"],
        "total_chunks": stats["total_chunks"],
    }
