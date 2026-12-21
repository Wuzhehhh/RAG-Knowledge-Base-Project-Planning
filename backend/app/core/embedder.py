"""向量化翻译官（Embedder）—— 离线入库与在线检索共用的模块。

作用：调用硅基流动的 BAAI/bge-m3 模型，把中文文本翻译成 1024 维浮点数向量。
- 离线入库时：批量把所有切片转成向量存进 ChromaDB
- 在线问答时：把用户的提问也转成向量，去 ChromaDB 里找“意思最近”的切片
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

# 自动加载项目根目录的 .env
load_dotenv()


class SiliconFlowEmbedder:
    """硅基流动 Embedding API 客户端封装（支持自动分批调用）。"""

    def __init__(self, batch_size: int = 32):
        api_key = os.getenv("SILICONFLOW_API_KEY")
        base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
        self.model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        self.batch_size = batch_size

        if not api_key:
            raise ValueError("缺少 SILICONFLOW_API_KEY，请检查项目根目录 .env 文件")

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量将多段文本转为向量列表，超过 batch_size 自动分批请求。"""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )
            # 按返回顺序取出每条文本对应的 1024 维向量
            batch_vectors = [item.embedding for item in response.data]
            all_vectors.extend(batch_vectors)

        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """将单条用户提问转为向量。"""
        return self.embed_texts([query])[0]
