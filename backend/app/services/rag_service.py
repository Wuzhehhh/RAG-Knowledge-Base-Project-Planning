"""业务编排层（RAGService）—— 后端的“大堂经理”。

作用：把 app/core/ 里的底层零件（解析、切片、向量化、向量库、BM25、精排、流式生成）
组装成面向业务的高层能力，供 api/ 路由直接调用，做到“路由薄、服务清、内核稳”。
"""
import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from app.schemas import ChatRequest, ChatResponse, RetrievedChunk
from app.core.loader import load_document
from app.core.chunker import split_pages_to_chunks
from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore
from app.core.retriever import HybridRetriever
from app.core.generator import RAGGenerator, REFUSAL_MESSAGE


BACKEND_DIR = Path(__file__).resolve().parents[2]
UPLOADS_DIR = BACKEND_DIR / "data" / "uploads"
SAMPLE_DOC_PATH = BACKEND_DIR / "data" / "docs" / "星云科技员工手册_2026.md"


def _format_sse(event: str, payload: dict) -> str:
    """按标准 Server-Sent Events（SSE）协议格式化单条消息。"""
    data_str = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data_str}\n\n"


class RAGService:
    """DocMind 核心业务服务（文档生命周期管理 + 可溯源流式问答）。"""

    def __init__(self, source_min_score: float = 0.10):
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self.source_min_score = source_min_score
        self.embedder = SiliconFlowEmbedder()
        self.vector_store = ChromaVectorStore()
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.generator = RAGGenerator(min_rerank_score=0.15, temperature=0.1)

    def _filter_effective_sources(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """过滤掉 Rerank 得分过低的凑数片段（小吴验收时提出的展示优化）。"""
        if not hits:
            return []
        if all(h.source_type == "rerank" for h in hits):
            filtered = [h for h in hits if h.score >= self.source_min_score]
            return filtered if filtered else hits[:1]
        return hits

    def list_documents(self) -> dict:
        """统计知识库内所有文档及其切片数量，供前端 Bento Grid 卡片展示。"""
        all_chunks = self.vector_store.get_all_chunks()
        counter = Counter(c.doc_name for c in all_chunks)
        docs = [
            {"doc_name": name, "chunk_count": counter[name]}
            for name in sorted(counter.keys())
        ]
        return {
            "total_docs": len(docs),
            "total_chunks": len(all_chunks),
            "documents": docs,
        }

    def ingest_file(
        self,
        file_path: Path,
        chunk_size: int = 260,
        chunk_overlap: int = 45,
    ) -> dict:
        """执行完整离线入库：删旧切片 -> 解析 -> 递归切片 -> 向量化 -> 落盘 -> 刷新 BM25。"""
        pages = load_document(file_path)
        chunks = split_pages_to_chunks(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"文档 {file_path.name} 未提取到有效文本内容")

        vectors = self.embedder.embed_texts([c.content for c in chunks])
        self.vector_store.delete_by_doc_name(file_path.name)
        inserted = self.vector_store.upsert_chunks(chunks, vectors)
        # 同步重建 BM25 内存索引，保证双路检索实时一致
        self.retriever.refresh_bm25()

        return {
            "doc_name": file_path.name,
            "pages": len(pages),
            "chunks_inserted": inserted,
            "total_chunks": self.vector_store.count(),
        }

    def delete_document(self, doc_name: str) -> dict:
        """删除指定文档的向量切片、上传原文件，并同步刷新 BM25 索引。"""
        existing_docs = self.vector_store.list_docs()
        if doc_name not in existing_docs:
            raise FileNotFoundError(f"知识库中不存在文档: {doc_name}")

        self.vector_store.delete_by_doc_name(doc_name)
        self.retriever.refresh_bm25()

        uploaded_file = UPLOADS_DIR / doc_name
        if uploaded_file.exists():
            uploaded_file.unlink()

        return {
            "deleted": doc_name,
            "total_chunks": self.vector_store.count(),
        }

    def chat(self, request: ChatRequest) -> ChatResponse:
        """普通一次性问答（返回完整 ChatResponse）。"""
        hits = self.retriever.search(
            query=request.query,
            top_k=request.top_k,
            recall_k=max(6, request.top_k * 2),
            doc_filter=request.doc_filter,
            use_rerank=True,
        )
        if self.generator.should_refuse(hits):
            return ChatResponse(answer=REFUSAL_MESSAGE, sources=[])

        effective_sources = self._filter_effective_sources(hits)
        return self.generator.generate(request.query, effective_sources)

    def chat_stream_sse(self, request: ChatRequest) -> Iterator[str]:
        """三段式 SSE 流式问答：先推 sources -> 再逐字推 token -> 最后推 done。"""
        hits = self.retriever.search(
            query=request.query,
            top_k=request.top_k,
            recall_k=max(6, request.top_k * 2),
            doc_filter=request.doc_filter,
            use_rerank=True,
        )

        if self.generator.should_refuse(hits):
            yield _format_sse("sources", {"sources": []})
            yield _format_sse("token", {"content": REFUSAL_MESSAGE})
            yield _format_sse("done", {"refused": True})
            return

        effective_sources = self._filter_effective_sources(hits)
        # 第 1 步：先把过滤后的有效引用原文发给前端，方便前端实时渲染 [1][2] 溯源卡片
        yield _format_sse(
            "sources",
            {"sources": [s.model_dump() for s in effective_sources]},
        )

        # 第 2 步：逐块推送 DeepSeek 流式吐出的文字
        for chunk_text in self.generator.generate_stream(request.query, effective_sources):
            yield _format_sse("token", {"content": chunk_text})

        # 第 3 步：告知前端本轮流式输出圆满结束
        yield _format_sse("done", {"refused": False})


# 全局懒加载单例，避免模块导入时立刻强连外部服务
_rag_service_instance: RAGService | None = None


def get_rag_service() -> RAGService:
    """获取全局唯一的 RAGService 实例。"""
    global _rag_service_instance
    if _rag_service_instance is None:
        _rag_service_instance = RAGService()
    return _rag_service_instance
