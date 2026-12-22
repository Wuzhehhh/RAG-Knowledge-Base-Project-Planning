r"""阶段 6：DocMind RAG 量化评测脚本（Hit@1 / Hit@3 / MRR / 库外拒答准确率）。

用途：用客观可复现的真实数据回答面试官必问题：
“你说你做了混合检索 + Rerank，怎么证明它真的比纯向量检索好？”

运行方式：
    .\.venv\Scripts\python.exe backend\eval\eval_rag.py
"""
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.embedder import SiliconFlowEmbedder
from app.core.vector_store import ChromaVectorStore
from app.core.retriever import HybridRetriever
from app.core.generator import RAGGenerator


# 16 道库内标准评测题（覆盖精确表单编号、数值条款、同义改写、跨章节细节）
IN_DOMAIN_CASES = [
    {"id": "Q01", "category": "精确编号", "query": "文档编号 HR-POL-2026-01 是什么时候生效的？", "must_contain": ["HR-POL-2026-01", "2026"]},
    {"id": "Q02", "category": "精确编号", "query": "表单编号 ATT-09 是用来干什么的？", "must_contain": ["ATT-09", "异常考勤申诉单"]},
    {"id": "Q03", "category": "精确编号", "query": "EXP-2026-01 要求在费用发生后多少天内提交？", "must_contain": ["EXP-2026-01", "30"]},
    {"id": "Q04", "category": "精确编号", "query": "资产回收单 IT-RET-04 需要在离职前几天办理？", "must_contain": ["IT-RET-04", "3 个工作日"]},
    {"id": "Q05", "category": "考勤规则", "query": "星云科技的核心工作时间是几点到几点？", "must_contain": ["10:00", "17:00"]},
    {"id": "Q06", "category": "考勤规则", "query": "每个月可以免责迟到几次？超过后每次扣多少钱？", "must_contain": ["3 次", "50 元"]},
    {"id": "Q07", "category": "假期政策", "query": "司龄满 5 年不满 10 年的员工每年有几天年假？", "must_contain": ["12 天"]},
    {"id": "Q08", "category": "假期政策", "query": "当年没休完的年假最晚可以结转到次年哪一天？", "must_contain": ["3 月 31 日"]},
    {"id": "Q09", "category": "假期政策", "query": "员工每年有几天全薪病假？连续请几天需要医院证明？", "must_contain": ["6 天", "二级甲等"]},
    {"id": "Q10", "category": "假期政策", "query": "实习生有年假吗？返校答辩假每个月有几天？", "must_contain": ["1 天", "返校答辩"]},
    {"id": "Q11", "category": "报销规范", "query": "晚上加班到几点可以企业滴滴免费打车？单次上限多少？", "must_contain": ["21:00", "150 元"]},
    {"id": "Q12", "category": "报销规范", "query": "工作日晚上加班餐补是多少钱一次？需要发票吗？", "must_contain": ["35 元", "无需提供发票"]},
    {"id": "Q13", "category": "差旅标准", "query": "去深圳出差住酒店每晚最高能报销多少钱？", "must_contain": ["650 元"]},
    {"id": "Q14", "category": "差旅标准", "query": "去成都出差酒店住宿上限多少？出差每天伙食补助多少？", "must_contain": ["480 元", "120 元"]},
    {"id": "Q15", "category": "同义改写", "query": "自带个人电脑办公每月能领多少折旧补贴，最多领几个月？", "must_contain": ["300 元", "24 个月"]},
    {"id": "Q16", "category": "信息安全", "query": "使用 AI 编程助手写公司代码时必须开启什么模式？", "must_contain": ["企业版隐私模式"]},
]

# 4 道库外防幻觉拒答题（知识库完全未提及，期望 100% 触发低分阈值拦截）
OUT_OF_DOMAIN_CASES = [
    "公司食堂每天中午提供哪些免费菜品？",
    "星云科技的年终奖通常是发几个月工资？",
    "公司班车早上从地铁站发车的时刻表是什么？",
    "公司健身房在几楼，需要提前预约吗？",
]


def is_hit(content: str, must_contain: list[str]) -> bool:
    """判断单个切片是否命中标准答案的核心事实关键词。"""
    return all(kw in content for kw in must_contain)


def evaluate_mode(
    mode_name: str,
    search_fn,
) -> dict:
    """统计单一检索模式的 Hit@1、Hit@3、MRR 与未命中明细。"""
    hit1 = 0
    hit3 = 0
    rr_sum = 0.0
    missed_top1: list[str] = []

    for case in IN_DOMAIN_CASES:
        hits = search_fn(case["query"])
        first_rank = None
        for rank, chunk in enumerate(hits[:3], start=1):
            if is_hit(chunk.content, case["must_contain"]):
                first_rank = rank
                break

        if first_rank == 1:
            hit1 += 1
        else:
            missed_top1.append(f"{case['id']}({case['category']})")

        if first_rank is not None:
            hit3 += 1
            rr_sum += 1.0 / first_rank

    total = len(IN_DOMAIN_CASES)
    return {
        "mode": mode_name,
        "total": total,
        "hit_at_1": round(hit1 / total, 4),
        "hit_at_3": round(hit3 / total, 4),
        "mrr": round(rr_sum / total, 4),
        "hit1_count": hit1,
        "hit3_count": hit3,
        "missed_top1": missed_top1,
    }


def main() -> None:
    store = ChromaVectorStore()
    if store.count() == 0:
        raise RuntimeError("向量库为空，请先运行 backend/test_stage1_ingest.py 入库示例文档")

    embedder = SiliconFlowEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    generator = RAGGenerator(min_rerank_score=0.15, temperature=0.1)

    print("=" * 76)
    print(f"DocMind 阶段 6 量化评测 | 库内 {len(IN_DOMAIN_CASES)} 题 + 库外拒答 {len(OUT_OF_DOMAIN_CASES)} 题")
    print("=" * 76)

    modes = [
        ("纯向量检索 (Baseline)", lambda q: retriever.search_vector_only(q, top_k=3)),
        ("纯 BM25 检索", lambda q: retriever.search_bm25_only(q, top_k=3)),
        ("RRF 混合融合", lambda q: retriever.search_hybrid_rrf(q, top_k=3, recall_k=6)),
        ("混合 + Rerank 精排 (DocMind)", lambda q: retriever.search(q, top_k=3, recall_k=6, use_rerank=True)),
    ]

    results = []
    for name, fn in modes:
        res = evaluate_mode(name, fn)
        results.append(res)
        print(
            f"\n▶ {res['mode']}\n"
            f"   Hit@1 = {res['hit_at_1']*100:5.1f}% ({res['hit1_count']}/{res['total']}) | "
            f"Hit@3 = {res['hit_at_3']*100:5.1f}% ({res['hit3_count']}/{res['total']}) | "
            f"MRR = {res['mrr']:.4f}"
        )
        if res["missed_top1"]:
            print(f"   Top-1 未直接命中：{', '.join(res['missed_top1'])}")

    # 评测库外防幻觉拒答准确率
    refused_ok = 0
    refusal_details = []
    for q in OUT_OF_DOMAIN_CASES:
        hits = retriever.search(q, top_k=3, recall_k=6, use_rerank=True)
        max_score = max((h.score for h in hits), default=0.0)
        refused = generator.should_refuse(hits)
        if refused:
            refused_ok += 1
        refusal_details.append({"query": q, "max_rerank_score": max_score, "refused": refused})

    refusal_acc = round(refused_ok / len(OUT_OF_DOMAIN_CASES), 4)
    print("\n" + "-" * 76)
    print(f"🛡️ 库外防幻觉拒答准确率 = {refusal_acc*100:.1f}% ({refused_ok}/{len(OUT_OF_DOMAIN_CASES)})")
    for item in refusal_details:
        print(f"   - max_score={item['max_rerank_score']:.4f} | refused={item['refused']} | {item['query']}")

    # 保存评测报告 JSON
    report = {
        "in_domain_results": results,
        "out_of_domain_refusal_accuracy": refusal_acc,
        "out_of_domain_details": refusal_details,
    }
    report_path = Path(__file__).resolve().parent / "eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 完整评测报告已保存至：{report_path}")


if __name__ == "__main__":
    main()
