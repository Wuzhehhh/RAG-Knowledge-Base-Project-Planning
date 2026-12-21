"""精排裁判（Reranker）—— 在线检索的“终极把关人”。

为什么初筛完还要再做一次 Rerank？
- 向量检索（双塔 Bi-Encoder）把“提问”和“切片”分开各自算向量，速度快但精度有限；
- Rerank（交叉编码器 Cross-Encoder）把“提问 + 候选切片”拼在一起逐字精读打分，
  算得慢但准得离谱！所以企业级 RAG 都是“粗排召回 10 条 → Rerank 精排挑前 3 条”。
"""
import os
import httpx
from dotenv import load_dotenv

from app.schemas import RetrievedChunk

load_dotenv()


class SiliconFlowReranker:
    """硅基流动 BAAI/bge-reranker-v2-m3 精排客户端封装。"""

    def __init__(self, timeout: float = 30.0):
        self.api_key = os.getenv("SILICONFLOW_API_KEY")
        base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
        self.endpoint = f"{base_url}/rerank"
        self.model = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError("缺少 SILICONFLOW_API_KEY，请检查项目根目录 .env 文件")

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 3,
    ) -> list[RetrievedChunk]:
        """对粗排候选片段逐字精读重新打分，返回最靠谱的前 top_n 条。"""
        if not candidates:
            return []

        payload = {
            "model": self.model,
            "query": query,
            "documents": [c.content for c in candidates],
            "top_n": min(top_n, len(candidates)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        reranked: list[RetrievedChunk] = []
        for item in data.get("results", []):
            orig_idx = item["index"]
            rel_score = round(float(item["relevance_score"]), 4)
            orig = candidates[orig_idx]
            reranked.append(
                RetrievedChunk(
                    chunk_id=orig.chunk_id,
                    doc_name=orig.doc_name,
                    page=orig.page,
                    content=orig.content,
                    score=rel_score,
                    source_type="rerank",
                )
            )
        return reranked
