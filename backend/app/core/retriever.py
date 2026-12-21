"""混合检索总控（HybridRetriever）—— 串联“向量 + BM25 + RRF 融合 + Rerank 精排”。

核心公式 —— RRF（Reciprocal Rank Fusion，倒数排名融合）：
    RRF_score(chunk) = sum( 1 / (k + rank) )，其中 k 默认取 60。

面试高频考点：为什么用 RRF 融合，而不直接把“向量分 + BM25 分”相加？
- 因为两路分数不在一个量纲上（向量余弦分在 0~1，BM25 分可能在 0~20），直接相加会被 BM25 彻底淹没；
- RRF 只看每一路的“名次 rank”，天然无量纲、不需要调权重，而且两路同时命中的切片会自动加分冲到最前面！
"""
from typing import Optional

from app.schemas import RetrievedChunk
from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore
from app.core.bm25_store import BM25Store
from app.core.reranker import SiliconFlowReranker


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_n: int = 10,
) -> list[RetrievedChunk]:
    """手写 RRF 倒数排名融合算法，把多路检索结果合并为统一排序列表。"""
    score_map: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk_id
            # RRF 核心：排第 1 名得 1/(60+1)，排第 2 名得 1/(60+2)，多路同时命中就累加
            score_map[cid] = score_map.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in chunk_map:
                chunk_map[cid] = hit

    sorted_ids = sorted(score_map.keys(), key=lambda cid: score_map[cid], reverse=True)

    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_n]:
        base = chunk_map[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                doc_name=base.doc_name,
                page=base.page,
                content=base.content,
                score=round(score_map[cid], 6),
                source_type="hybrid",
            )
        )
    return fused


class HybridRetriever:
    """DocMind 核心检索引擎：支持纯向量、纯 BM25、RRF 混合、混合+Rerank 四种模式。"""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedder: SiliconFlowEmbedder,
        reranker: Optional[SiliconFlowReranker] = None,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker or SiliconFlowReranker()
        self.bm25_store = BM25Store()
        self.refresh_bm25()

    def refresh_bm25(self) -> int:
        """从 ChromaDB 同步全部切片，重建内存 BM25 索引（入库/删文档后调用）。"""
        all_chunks = self.vector_store.get_all_chunks()
        self.bm25_store.build_index(all_chunks)
        return len(all_chunks)

    def search_vector_only(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """模式 1：纯向量检索。"""
        q_vec = self.embedder.embed_query(query)
        return self.vector_store.search(q_vec, top_k=top_k, doc_filter=doc_filter)

    def search_bm25_only(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """模式 2：纯 BM25 关键词检索。"""
        return self.bm25_store.search(query, top_k=top_k, doc_filter=doc_filter)

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 5,
        recall_k: int = 8,
        doc_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """模式 3：向量 + BM25 双路召回 + RRF 融合（不含 Rerank）。"""
        vec_hits = self.search_vector_only(query, top_k=recall_k, doc_filter=doc_filter)
        bm25_hits = self.search_bm25_only(query, top_k=recall_k, doc_filter=doc_filter)
        return reciprocal_rank_fusion([vec_hits, bm25_hits], k=60, top_n=top_k)

    def search(
        self,
        query: str,
        top_k: int = 3,
        recall_k: int = 8,
        doc_filter: Optional[str] = None,
        use_rerank: bool = True,
    ) -> list[RetrievedChunk]:
        """模式 4（生产默认）：双路召回 → RRF 粗排融合 → Rerank 精排 Top-K。"""
        candidates = self.search_hybrid_rrf(
            query=query,
            top_k=max(recall_k, top_k),
            recall_k=recall_k,
            doc_filter=doc_filter,
        )
        if not candidates:
            return []
        if not use_rerank:
            return candidates[:top_k]
        return self.reranker.rerank(query=query, candidates=candidates, top_n=top_k)
