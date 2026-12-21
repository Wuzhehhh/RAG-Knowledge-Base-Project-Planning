"""可溯源防幻觉生成器（RAGGenerator）—— RAG 链路的最后一步“G（Generation）”。

防幻觉三板斧：
1. 精排低分硬拦截：如果 Rerank 最高分低于阈值 min_score（说明库里压根没相关资料），直接拒答、不浪费 Token；
2. 严格 System Prompt：强制 DeepSeek 只根据参考资料作答，句末标 [1][2] 引用角标，未提及内容老实声明不知道；
3. 低温生成（temperature=0.1）：压低模型的“自由发挥欲”，最大程度忠实于原文事实。
"""
import os
from typing import Iterator
from dotenv import load_dotenv
from openai import OpenAI

from app.schemas import ChatResponse, RetrievedChunk

load_dotenv()

REFUSAL_MESSAGE = "抱歉，当前知识库中未找到与您问题直接相关的资料，我无法为您编造答案。请尝试换个问法或上传相关文档。"

SYSTEM_PROMPT = """你是企业知识库问答助手 DocMind。请严格遵守以下三条铁律：
1. 绝对忠实原文：只能根据下方【参考资料】中的内容回答问题，严禁使用资料之外的常识或自行脑补数字、日期、条款。
2. 强制引用溯源：每得出一个事实结论，必须在对应句末标注参考资料编号，格式为 [1]、[2]（多个来源可写 [1][2]）。
3. 诚实拒答：如果【参考资料】中没有足以回答该问题的信息，请直接回复：“当前知识库中未找到相关资料，无法回答该问题。”，绝不胡编乱造。

回答要求：结论先行、条理清晰、简洁准确。"""


def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    """把检索到的 Top-K 片段拼成带 [1][2] 编号的参考资料块。"""
    lines: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{idx}]（来源：{chunk.doc_name}，第 {chunk.page} 页）\n{chunk.content}"
        )
    return "\n\n".join(lines)


class RAGGenerator:
    """基于 DeepSeek（OpenAI 兼容接口）的防幻觉可溯源问答生成器。"""

    def __init__(self, min_rerank_score: float = 0.15, temperature: float = 0.1):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.min_rerank_score = min_rerank_score
        self.temperature = temperature

        if not api_key:
            raise ValueError("缺少 DEEPSEEK_API_KEY，请检查项目根目录 .env 文件")

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def should_refuse(self, chunks: list[RetrievedChunk]) -> bool:
        """判断是否触发硬阈值拒答（空召回，或 Rerank 最高分低于及格线）。"""
        if not chunks:
            return True
        # 仅当结果经过 Rerank（0~1 绝对相关度分）时才做阈值拦截，避免误伤 RRF 小数分
        if all(c.source_type == "rerank" for c in chunks):
            max_score = max(c.score for c in chunks)
            if max_score < self.min_rerank_score:
                return True
        return False

    def _build_messages(self, query: str, chunks: list[RetrievedChunk]) -> list[dict]:
        """组装发给 DeepSeek 的 system + user 消息列表。"""
        context_block = _build_context_block(chunks)
        user_content = (
            f"【参考资料】\n{context_block}\n\n"
            f"【用户问题】\n{query}\n\n"
            f"请严格依据【参考资料】作答，并在关键结论句末标注 [1][2] 引用角标："
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> ChatResponse:
        """非流式生成：一次性返回完整 ChatResponse（适合评测与单元测试）。"""
        if self.should_refuse(chunks):
            return ChatResponse(answer=REFUSAL_MESSAGE, sources=[])

        messages = self._build_messages(query, chunks)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stream=False,
        )
        answer = (resp.choices[0].message.content or "").strip()
        return ChatResponse(answer=answer, sources=chunks)

    def generate_stream(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> Iterator[str]:
        """流式生成（yield 逐块吐字）：为阶段 4 的 FastAPI SSE 接口直接供流。"""
        if self.should_refuse(chunks):
            yield REFUSAL_MESSAGE
            return

        messages = self._build_messages(query, chunks)
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield delta
