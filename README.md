# DocMind —— 可溯源企业级 RAG 知识库问答助手

面向私有文档（PDF / Markdown / TXT）的轻量生产级 RAG 全栈应用。**不套用 LangChain 黑盒框架**，纯 Python 手写递归语义切片、混合检索（向量 + BM25 + RRF 融合）、Rerank 精排、防幻觉带 `[1]` 引用溯源生成与三段式 SSE 流式问答，搭配 Apple.com 极简风 Vue3 + TypeScript 前端。

---

## 核心架构

- **离线入库（Indexing）**：文档解析（PDF/MD/TXT 保留页码）→ 纯 Python 递归语义切片（Overlap 重叠 + Metadata）→ `BAAI/bge-m3` 1024 维向量化 → 本地持久化 ChromaDB + 同步 BM25 索引
- **在线问答（Querying）**：向量 + BM25 双路召回（含表单编号正则保护）→ 手写 RRF 倒数排名融合 → `BAAI/bge-reranker-v2-m3` 精排与低分阈值硬拒答 → DeepSeek 防幻觉带 `[1]` 引用 Prompt + SSE 流式输出
- **全栈交互**：FastAPI + Pydantic（`api / services / core` 三层架构）+ Vue3 + TypeScript（毛玻璃顶栏、Bento Grid 知识库管理、点击 `[1]` 蓝色角标高亮定位原文）
- **量化评测**：内置纯向量 vs 混合+重排 Hit Rate / MRR 评测脚本，用真实数据验证检索收益

---

## 量化评测战果（16 题库内 + 4 题库外防幻觉）

运行 `.\.venv\Scripts\python.exe backend\eval\eval_rag.py` 实测结果（完整报告见 `backend/eval/eval_report.json`）：

| 检索模式 | Hit@1 | Hit@3 | MRR | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| 纯向量检索（Baseline） | 93.8% (15/16) | 93.8% (15/16) | 0.9375 | 精确表单编号 `ATT-09` 未命中 |
| RRF 混合融合 | **100.0% (16/16)** | **100.0% (16/16)** | **1.0000** | 编号正则保护 + BM25 救回 |
| **混合 + Rerank 精排（DocMind）** | **100.0% (16/16)** | **100.0% (16/16)** | **1.0000** | **库外防幻觉拒答准确率 100% (4/4)** |

---

## 快速启动指南（Windows PowerShell）

### 1. 配置环境变量
复制项目根目录的 `.env.example` 为 `.env`，填入你的 DeepSeek 与硅基流动（SiliconFlow）API Key：
```powershell
Copy-Item .env.example .env
```

### 2. 启动后端（FastAPI，端口 8000）
首次使用请先安装 Python 依赖，然后启动后端服务：
```powershell
# 安装后端依赖（如已安装可跳过）
.\.venv\Scripts\pip.exe install -r backend\requirements.txt

# 首次运行可先入库示例《星云科技员工手册_2026.md》
.\.venv\Scripts\python.exe backend\test_stage1_ingest.py

# 启动 FastAPI 后端（开启热重载）
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --port 8000
```
- 后端健康检查：http://127.0.0.1:8000/health
- Swagger 交互式接口文档：http://127.0.0.1:8000/docs

### 3. 启动前端（Vue3 + Vite，端口 5173）
新开一个终端窗口运行：
```powershell
# 安装前端依赖（首次运行）
npm.cmd --prefix frontend install

# 启动前端开发服务器
npm.cmd --prefix frontend run dev
```
- 打开浏览器访问：http://localhost:5173/

---

## 目录结构

```text
rag-知识问答/
├── backend/
│   ├── app/
│   │   ├── schemas.py              # Pydantic 数据契约
│   │   ├── main.py                 # FastAPI 总入口 + CORS + /health
│   │   ├── api/                    # 路由层（docs.py / chat.py）
│   │   ├── services/               # 业务编排层（rag_service.py）
│   │   └── core/                   # 纯 Python RAG 核心引擎（8 个模块）
│   ├── data/docs/                  # 示例知识库文档
│   └── test_stage*.py              # 各阶段自动化验收脚本
└── frontend/
    └── src/
        ├── types/rag.ts            # TypeScript 数据契约
        ├── services/ragApi.ts      # API 与 fetch POST SSE 流式解析器
        ├── App.vue                 # Apple 极简风 Bento Grid + 溯源工作台
        └── style.css               # Apple Design Tokens 样式系统
```
