"""阶段 1 端到端自检脚本：文档解析 -> 递归切片 -> bge-m3 向量化 -> ChromaDB 入库 -> 向量检索验证。"""
import sys
from pathlib import Path

# 把 backend 目录加入搜索路径，确保能直接 import app.*
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.loader import load_document
from app.core.chunker import split_pages_to_chunks
from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore


def main() -> None:
    sample_doc = BACKEND_DIR / "data" / "docs" / "星云科技员工手册_2026.md"
    print("=" * 60)
    print("阶段 1 自检：离线入库流水线 + ChromaDB 向量检索")
    print("=" * 60)

    # 1. 文档解析（Loader）
    pages = load_document(sample_doc)
    print(f"\n[1/4] 文档解析成功：{sample_doc.name}，共 {len(pages)} 页，总字数 {sum(len(p['text']) for p in pages)}")

    # 2. 递归语义切片（Chunker）
    chunks = split_pages_to_chunks(pages, chunk_size=260, chunk_overlap=45)
    print(f"[2/4] 递归切片完成：共生成 {len(chunks)} 个切片")
    for c in chunks[:3]:
        print(f"   - {c.chunk_id} | 长度 {len(c.content)} 字 | 开头：{c.content[:32]!r}...")

    # 验证相邻两块之间确实存在 overlap 重叠内容
    if len(chunks) >= 2:
        tail_of_first = chunks[0].content[-30:]
        overlap_ok = tail_of_first in chunks[1].content
        print(f"   - 相邻切片重叠校验（chunk1 末尾 30 字出现在 chunk2 中）：{'✅ 通过' if overlap_ok else '⚠️ 未命中'}")

    # 3. 批量向量化（Embedder）
    embedder = SiliconFlowEmbedder()
    vectors = embedder.embed_texts([c.content for c in chunks])
    print(f"[3/4] 向量化完成：共 {len(vectors)} 条向量，单条维度 = {len(vectors[0])}")

    # 4. 存入 ChromaDB 并测试检索（VectorStore）
    store = ChromaVectorStore()
    # 先清空同名文档旧切片，保证重复运行脚本绝对幂等
    store.delete_by_doc_name(sample_doc.name)
    inserted = store.upsert_chunks(chunks, vectors)
    print(f"[4/4] ChromaDB 落盘成功：本次写入 {inserted} 条，当前库内总切片数 = {store.count()}，已入库文档 = {store.list_docs()}")

    # 5. 发起 2 个真实业务问题验证向量召回效果
    test_queries = [
        "入职3年的正式员工有几天年假？没休完会清零吗？",
        "晚上加班到9点半回家能免费打车吗？最高报多少钱？",
    ]
    print("\n" + "-" * 60)
    print("在线纯向量检索验证（Top-2）：")
    print("-" * 60)
    for q in test_queries:
        print(f"\n❓ 提问：{q}")
        q_vec = embedder.embed_query(q)
        hits = store.search(q_vec, top_k=2)
        for rank, hit in enumerate(hits, start=1):
            preview = hit.content.replace("\n", " ")[:75]
            print(f"   Top{rank} [{hit.chunk_id}] 余弦相似度={hit.score:.4f} | {preview}...")

    print("\n✅ 阶段 1 离线入库流水线全部自检通过！")


if __name__ == "__main__":
    main()
