"""DocMind 核心数据契约（Pydantic 模型）。

作用：在动手写切片、检索、生成和接口前，先统一整个系统的数据格式。
- 离线入库层产出 DocumentChunk
- 在线检索/重排层产出 RetrievedChunk
- 前端请求与后端响应使用 ChatRequest / ChatResponse
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """文档切片模型 —— 离线入库的最小信息砖块。"""

    chunk_id: str = Field(..., description="唯一切片标识，如 '手册.pdf_p3_c2'")
    doc_name: str = Field(..., description="来源文件名，用于前端展示出处")
    page: int = Field(default=1, ge=1, description="所在页码（从 1 开始）")
    content: str = Field(..., min_length=1, description="切片正文内容")


class RetrievedChunk(DocumentChunk):
    """检索命中模型 —— 继承 DocumentChunk，额外补充得分与召回来源。"""

    score: float = Field(..., description="相关度得分（向量相似度 / RRF 分 / Rerank 分）")
    source_type: Literal["vector", "bm25", "hybrid", "rerank"] = Field(
        default="hybrid",
        description="该片段最终来自哪一阶段：纯向量 / BM25 / 混合融合 / 精排重排",
    )


class ChatRequest(BaseModel):
    """前端发来的问答请求。"""

    query: str = Field(..., min_length=1, description="用户的自然语言提问，不能为空")
    top_k: int = Field(default=3, ge=1, le=10, description="最终送给大模型参考的片段条数（1~10）")
    doc_filter: Optional[str] = Field(
        default=None,
        description="可选：只检索指定文档（填文件名）；为 None 时查全库",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "入职3年的正式员工有几天年假？",
                    "top_k": 3,
                    "doc_filter": None,
                }
            ]
        }
    }


class ChatResponse(BaseModel):
    """问答最终响应（含带角标答案 + 原文溯源列表）。"""

    answer: str = Field(..., description="大模型基于参考片段生成的答案，带 [1][2] 引用角标")
    sources: list[RetrievedChunk] = Field(
        default_factory=list,
        description="本轮回答实际引用的原文片段，用于前端点击角标高亮溯源",
    )


if __name__ == "__main__":
    # 1. 正常数据自检
    hit = RetrievedChunk(
        chunk_id="员工手册.pdf_p2_c1",
        doc_name="员工手册.pdf",
        page=2,
        content="正式员工每年享有 5 天带薪年假。",
        score=0.96,
        source_type="rerank",
    )
    req = ChatRequest(query="年假有几天？", top_k=3)
    resp = ChatResponse(answer="正式员工每年享有 5 天带薪年假 [1]。", sources=[hit])
    print("✅ 正常数据校验通过：")
    print(resp.model_dump_json(indent=2))

    # 2. 故意传非法参数，验证 Pydantic 拦截能力
    try:
        ChatRequest(query="", top_k=99)
    except Exception as e:
        print("\n✅ 非法数据拦截成功（符合预期）：")
        print(e)
