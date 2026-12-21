"""阶段 0 连通性自检脚本：验证 DeepSeek Chat + 硅基流动 Embedding + Rerank 三项 API 全通。"""
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import httpx

# 加载项目根目录的 .env
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def test_deepseek() -> None:
    print("1) 正在测试 DeepSeek Chat API...")
    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )
    resp = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[{"role": "user", "content": "用一句话说明什么是 RAG，不超过25字。"}],
        max_tokens=60,
    )
    print(f"   ✅ DeepSeek 回复：{resp.choices[0].message.content.strip()}")


def test_embedding() -> None:
    print("2) 正在测试硅基流动 Embedding API (BAAI/bge-m3)...")
    client = OpenAI(
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
    )
    resp = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        input=["RAG 是检索增强生成技术"],
    )
    vec = resp.data[0].embedding
    print(f"   ✅ Embedding 成功！向量维度：{len(vec)}，前 3 维预览：{[round(x, 4) for x in vec[:3]]}")


def test_rerank() -> None:
    print("3) 正在测试硅基流动 Rerank API (BAAI/bge-reranker-v2-m3)...")
    url = f"{os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1').rstrip('/')}/rerank"
    headers = {
        "Authorization": f"Bearer {os.getenv('SILICONFLOW_API_KEY')}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        "query": "什么是混合检索？",
        "documents": [
            "今天重庆的天气非常适合去吃火锅。",
            "混合检索结合了向量语义检索与 BM25 关键词检索，再通过 RRF 算法融合排序。",
        ],
    }
    resp = httpx.post(url, headers=headers, json=payload, timeout=30.0)
    resp.raise_for_status()
    results = resp.json()["results"]
    top = results[0]
    print(f"   ✅ Rerank 成功！最相关文档索引={top['index']}，相关性得分={top['relevance_score']:.4f}")


if __name__ == "__main__":
    test_deepseek()
    test_embedding()
    test_rerank()
    print("\n🎉 阶段 0 三大核心 API 连通性自检全部通过！")
