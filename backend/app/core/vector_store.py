"""向量数据库封装（VectorStore / ChromaDB）—— 离线入库的终点 & 在线检索的起点。

作用：
1. 持久化存储每个切片的：chunk_id、向量坐标、原文 content、元数据（doc_name, page）。
2. 使用余弦相似度（cosine）衡量“两句话意思近不近”——只看方向夹角，不受文本长短影响。
3. 支持按文档名过滤检索、按文档名删除旧数据（方便重复上传同名文件时干净覆盖）。
"""
from pathlib import Path
from typing import Optional
import chromadb

from app.schemas import DocumentChunk, RetrievedChunk


# 默认把向量库数据持久化在 backend/data/chroma_db
DEFAULT_PERSIST_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma_db"


class ChromaVectorStore:
    """ChromaDB 本地持久化向量库封装。"""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = "docmind_chunks",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # PersistentClient 会把数据真正落盘到硬盘，重启程序数据不丢
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            # 指定距离函数为余弦距离（cosine），范围 [0, 2]，越接近 0 表示越相似
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """幂等写入（存在则更新，不存在则新增）切片及其向量。"""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks 与 embeddings 数量不一致")
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.content for c in chunks],
            metadatas=[{"doc_name": c.doc_name, "page": c.page} for c in chunks],
        )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """用提问向量检索最相似的 Top-K 切片。"""
        if self.count() == 0:
            return []

        where_clause = {"doc_name": doc_filter} if doc_filter else None
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        hits: list[RetrievedChunk] = []
        for chunk_id, content, meta, dist in zip(ids, docs, metas, distances):
            # Chroma 余弦距离 = 1 - 余弦相似度，所以还原为“越大越相似”的分数
            similarity = round(1.0 - float(dist), 4)
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_name=meta["doc_name"],
                    page=int(meta["page"]),
                    content=content,
                    score=similarity,
                    source_type="vector",
                )
            )
        return hits

    def delete_by_doc_name(self, doc_name: str) -> None:
        """删除某个文档下的全部切片（用于文档更新或用户删除文档）。"""
        self.collection.delete(where={"doc_name": doc_name})

    def list_docs(self) -> list[str]:
        """返回当前知识库里所有已入库的去重文档名。"""
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        return sorted({m["doc_name"] for m in metadatas if m and "doc_name" in m})

    def get_all_chunks(self, doc_filter: Optional[str] = None) -> list[DocumentChunk]:
        """读取库中所有（或指定文档的）切片，供 BM25 索引同步构建使用。"""
        where_clause = {"doc_name": doc_filter} if doc_filter else None
        data = self.collection.get(where=where_clause, include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        chunks: list[DocumentChunk] = []
        for chunk_id, content, meta in zip(ids, docs, metas):
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_name=meta["doc_name"],
                    page=int(meta["page"]),
                    content=content,
                )
            )
        return chunks

    def count(self) -> int:
        """返回库中当前切片总数。"""
        return self.collection.count()
