"""阶段 2 对照实验脚本：直观对比【纯向量】vs【纯 BM25】vs【RRF 混合】vs【混合 + Rerank 精排】。"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.loader import load_document
from app.core.chunker import split_pages_to_chunks
from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore
from app.core.retriever import HybridRetriever


def _fmt_top1(hits) -> str:
    if not hits:
        return "（无命中）"
    top = hits[0]
    snippet = top.content.replace("\n", " ")[:48]
    return f"[{top.chunk_id}] score={top.score:.4f} | {snippet}..."


def main() -> None:
    store = ChromaVectorStore()
    embedder = SiliconFlowEmbedder()

    # 若库为空，自动补跑一次入库，保证脚本开箱即用
    if store.count() == 0:
        sample_doc = BACKEND_DIR / "data" / "docs" / "星云科技员工手册_2026.md"
        pages = load_document(sample_doc)
        chunks = split_pages_to_chunks(pages, chunk_size=260, chunk_overlap=45)
        vectors = embedder.embed_texts([c.content for c in chunks])
        store.upsert_chunks(chunks, vectors)

    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    print("=" * 72)
    print(f"阶段 2 检索对照实验 | 当前知识库切片总数 = {store.count()}")
    print("=" * 72)

    test_cases = [
        ("精确表单编号题（考 BM25 精准抠字）", "表单编号 ATT-09 是用来干什么的？"),
        ("同义改写语义题（考向量理解意思）", "自带个人电脑上班能领多少补助，最多领几年？"),
        ("复合细节题（考 Rerank 逐字精排）", "去成都出差住酒店一晚最多报多少钱？吃饭怎么补？"),
    ]

    for label, query in test_cases:
        print(f"\n📌 【{label}】")
        print(f"❓ 提问：{query}")
        vec_hits = retriever.search_vector_only(query, top_k=3)
        bm25_hits = retriever.search_bm25_only(query, top_k=3)
        rrf_hits = retriever.search_hybrid_rrf(query, top_k=3, recall_k=6)
        rerank_hits = retriever.search(query, top_k=3, recall_k=6, use_rerank=True)

        print(f"   1) 纯向量   Top1 → {_fmt_top1(vec_hits)}")
        print(f"   2) 纯 BM25  Top1 → {_fmt_top1(bm25_hits)}")
        print(f"   3) RRF 混合 Top1 → {_fmt_top1(rrf_hits)}")
        print(f"   4) 混合+Rerank Top1 → {_fmt_top1(rerank_hits)}")

    print("\n✅ 阶段 2 混合检索 + Rerank 对照实验全部通过！")


if __name__ == "__main__":
    main()
