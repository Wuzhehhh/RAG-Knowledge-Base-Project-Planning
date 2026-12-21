# DocMind —— 可溯源企业级 RAG 知识库问答助手

面向私有文档（PDF / Markdown / TXT）的轻量生产级 RAG 全栈应用。不套用黑盒框架，纯 Python 手写文档切片、混合检索（向量 + BM25 + RRF 融合）、Rerank 精排、防幻觉引用生成与 SSE 流式问答。

## 核心架构
- **离线入库（Indexing）**：文档解析 → 递归语义切片（Overlap + Metadata）→ ChromaDB 向量存储 + BM25 索引
- **在线问答（Querying）**：双路召回 → RRF 融合 → Rerank 精排 → 防幻觉引用 Prompt → DeepSeek SSE 流式输出
- **全栈交互**：FastAPI + Pydantic + Vue3 + TypeScript（Apple 极简风 + 原文溯源高亮）
- **量化评测**：内置 Hit Rate / MRR 评测脚本，验证混合检索与重排的真实收益
