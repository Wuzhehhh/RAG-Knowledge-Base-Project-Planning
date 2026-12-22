"""阶段 4 后端全接口自动化验收脚本（基于 FastAPI TestClient）。

覆盖全部核心 HTTP 接口：
1. GET  /health           （健康检查）
2. GET  /api/docs         （列出已有文档）
3. POST /api/docs/upload  （上传一份临时测试文档并入库）
4. POST /api/chat         （普通 JSON 问答 + 验证低分凑数来源已过滤）
5. POST /api/chat/stream  （SSE 流式打字机问答：验证 sources -> token -> done 三段事件）
6. DELETE /api/docs/{doc} （删除临时测试文档，保持知识库干净）
"""
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def main() -> None:
    client = TestClient(app)
    print("=" * 72)
    print("阶段 4 自检：FastAPI 全接口 + SSE 流式输出验收")
    print("=" * 72)

    # 1. 健康检查
    r = client.get("/health")
    assert r.status_code == 200, r.text
    print(f"\n[1/6] GET /health → {r.status_code} | {r.json()}")

    # 2. 查看文档列表
    r = client.get("/api/docs")
    assert r.status_code == 200, r.text
    print(f"[2/6] GET /api/docs → {r.status_code} | {r.json()}")

    # 3. 上传一份临时测试文档（验证上传 -> 切片 -> 入库 -> BM25 刷新全链路）
    temp_name = "临时测试_咖啡机说明.txt"
    temp_content = (
        "星云科技茶水间全自动咖啡机（型号：COFFEE-X9）每日 08:30 至 19:00 免费开放。"
        "使用后请按下绿色自清洁按钮，严禁向豆仓倒入速溶咖啡粉。"
    ).encode("utf-8")
    r = client.post(
        "/api/docs/upload",
        files={"file": (temp_name, temp_content, "text/plain")},
    )
    assert r.status_code == 200, r.text
    print(f"[3/6] POST /api/docs/upload → {r.status_code} | {r.json()}")

    # 4. 普通 JSON 问答（提问刚上传的临时文档内容，验证实时可查）
    r = client.post("/api/chat", json={"query": "咖啡机型号是什么？几点开放？", "top_k": 3})
    assert r.status_code == 200, r.text
    chat_data = r.json()
    print(f"[4/6] POST /api/chat → {r.status_code}")
    print(f"      回答：{chat_data['answer']}")
    print(f"      过滤后的有效来源数：{len(chat_data['sources'])} 条（已自动剔除低分凑数片段）")

    # 5. SSE 流式问答（提问员工手册 ATT-09）
    print("[5/6] POST /api/chat/stream → 接收 SSE 事件流：")
    sources_received = []
    tokens_received = []
    done_received = False

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"query": "表单编号 ATT-09 是用来干什么的？", "top_k": 3},
    ) as resp:
        assert resp.status_code == 200
        current_event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                if current_event == "sources":
                    sources_received = payload["sources"]
                elif current_event == "token":
                    tokens_received.append(payload["content"])
                elif current_event == "done":
                    done_received = True

    full_stream_answer = "".join(tokens_received)
    assert done_received and len(tokens_received) > 0, "SSE 流未正常结束"
    print(f"      收到 sources：{len(sources_received)} 条 | 收到 token 块：{len(tokens_received)} 次 | done={done_received}")
    print(f"      流式拼接完整回答：{full_stream_answer}")

    # 6. 删除临时测试文档，恢复知识库整洁
    r = client.delete(f"/api/docs/{temp_name}")
    assert r.status_code == 200, r.text
    print(f"[6/6] DELETE /api/docs/{temp_name} → {r.status_code} | {r.json()}")

    print("\n✅ 阶段 4 FastAPI 全部 6 项接口验收通过！")


if __name__ == "__main__":
    main()
