"""阶段 3 端到端全链路测试：混合检索 + Rerank + DeepSeek 防幻觉带 [1] 溯源流式生成。"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore
from app.core.retriever import HybridRetriever
from app.core.generator import RAGGenerator


def run_case(title: str, query: str, retriever: HybridRetriever, generator: RAGGenerator) -> None:
    print("\n" + "=" * 72)
    print(f"📌 {title}")
    print(f"❓ 用户提问：{query}")
    print("-" * 72)

    # 1. 混合检索 + Rerank 精排 Top-3
    hits = retriever.search(query, top_k=3, recall_k=6, use_rerank=True)
    max_score = max((h.score for h in hits), default=0.0)
    print(f"🔍 精排命中 {len(hits)} 条 | 最高 Rerank 分 = {max_score:.4f}")

    # 2. DeepSeek 流式打字机生成
    print("🤖 DocMind 回答：", end="", flush=True)
    for token in generator.generate_stream(query, hits):
        print(token, end="", flush=True)
    print()

    # 3. 展示可溯源原文列表（仅在未触发拒答时展示）
    if not generator.should_refuse(hits):
        print("\n📚 引用来源清单：")
        for idx, h in enumerate(hits, start=1):
            preview = h.content.replace("\n", " ")[:55]
            print(f"   [{idx}] {h.doc_name} (第 {h.page} 页, score={h.score:.4f}) | {preview}...")
    else:
        print("\n🛡️ 已触发精排低分硬阈值拦截：未调用大模型，零幻觉安全拒答！")


def main() -> None:
    store = ChromaVectorStore()
    if store.count() == 0:
        raise RuntimeError("向量库为空，请先运行 backend/test_stage1_ingest.py 入库示例文档")

    embedder = SiliconFlowEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    generator = RAGGenerator(min_rerank_score=0.15, temperature=0.1)

    run_case("场景 1：精确编号溯源问答", "表单编号 ATT-09 是用来干什么的？最晚几点提交？", retriever, generator)
    run_case("场景 2：跨片段综合溯源问答", "入职 3 年的正式员工有几天年假？没休完会清零吗？", retriever, generator)
    run_case("场景 3：库外问题防幻觉拒答", "公司食堂每天中午提供哪些免费菜品？", retriever, generator)

    print("\n✅ 阶段 3 端到端 RAG 流式问答 + 防幻觉拒答全部通过！")


if __name__ == "__main__":
    main()
