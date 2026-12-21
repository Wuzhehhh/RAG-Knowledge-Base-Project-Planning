"""BM25 关键词检索引擎（BM25Store）—— 混合检索的“精准抠字眼”专家。

为什么有了向量检索还需要 BM25？
- 向量检索擅长“懂意思”（比如“自带电脑”匹配到“BYOD 模式”），但对精确编号（如 EXP-2026-01、ATT-09）、
  型号、人名、专有名词往往不够敏感。
- BM25 按词频（TF）和逆文档频率（IDF）精确打分，专治各种“字面精确匹配”场景。
"""
import re
from typing import Optional
import jieba
from rank_bm25 import BM25Okapi

from app.schemas import DocumentChunk, RetrievedChunk

# 静默 jieba 启动时的词典加载日志，让终端输出更清爽
jieba.setLogLevel(jieba.logging.WARNING)

# 匹配企业文档中常见的英数编号（如 EXP-2026-01、ATT-09、HR-POL-2026-01、BYOD）
CODE_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+")
PUNCT_PATTERN = re.compile(r"^[\W_]+$", re.UNICODE)


def tokenize_zh(text: str) -> list[str]:
    """中英文混合分词器：
    1. 优先完整保留带连字符的编号（如 EXP-2026-01），防止被 jieba 拆碎；
    2. 其余部分用 jieba 搜索引擎模式切分，并转小写、过滤纯标点符号。
    """
    special_codes = [m.group(0).lower() for m in CODE_TOKEN_PATTERN.finditer(text)]
    words = jieba.lcut_for_search(text.lower())

    tokens = [
        w.strip()
        for w in words
        if w.strip() and not PUNCT_PATTERN.match(w.strip())
    ]
    # 把完整编号也加入词袋，确保用户搜“ATT-09”能一击命中
    tokens.extend(special_codes)
    return tokens


class BM25Store:
    """基于 rank_bm25 的内存关键词检索索引。"""

    def __init__(self, chunks: Optional[list[DocumentChunk]] = None):
        self.chunks: list[DocumentChunk] = []
        self.bm25: Optional[BM25Okapi] = None
        if chunks:
            self.build_index(chunks)

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """根据切片列表构建（或重建）BM25 倒排索引。"""
        self.chunks = list(chunks)
        if not self.chunks:
            self.bm25 = None
            return
        tokenized_corpus = [tokenize_zh(c.content) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """按 BM25 相关性得分返回 Top-K 切片（自动过滤 0 分无关片段）。"""
        if not self.bm25 or not self.chunks:
            return []

        query_tokens = tokenize_zh(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        scored_items: list[tuple[DocumentChunk, float]] = []
        for chunk, score in zip(self.chunks, scores):
            if doc_filter and chunk.doc_name != doc_filter:
                continue
            if score > 0:
                scored_items.append((chunk, float(score)))

        scored_items.sort(key=lambda item: item[1], reverse=True)

        hits: list[RetrievedChunk] = []
        for chunk, score in scored_items[:top_k]:
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    page=chunk.page,
                    content=chunk.content,
                    score=round(score, 4),
                    source_type="bm25",
                )
            )
        return hits
