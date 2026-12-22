/**
 * DocMind API 客户端封装
 *
 * 重点：前端为什么用 fetch + ReadableStream 消费 SSE，而不用浏览器自带的 EventSource？
 * - 浏览器自带的 EventSource 只支持 GET 请求，无法在 body 里传 JSON（query / top_k / doc_filter）；
 * - 使用 fetch(POST) + response.body.getReader()，既能传结构化 JSON，又能逐块解析标准 SSE 事件流！
 */
import type {
  ChatRequestPayload,
  DocsListResponse,
  RetrievedChunk,
  UploadResponse,
} from "../types/rag";

const API_BASE = import.meta.env.VITE_API_BASE || "";

export async function fetchDocuments(): Promise<DocsListResponse> {
  const res = await fetch(`${API_BASE}/api/docs`);
  if (!res.ok) {
    throw new Error(`获取文档列表失败 (${res.status})`);
  }
  return res.json();
}

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/docs/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "上传失败" }));
    throw new Error(err.detail || `上传失败 (${res.status})`);
  }
  return res.json();
}

export async function deleteDocument(docName: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/docs/${encodeURIComponent(docName)}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "删除失败" }));
    throw new Error(err.detail || `删除失败 (${res.status})`);
  }
}

export interface StreamChatCallbacks {
  onSources: (sources: RetrievedChunk[]) => void;
  onToken: (token: string) => void;
  onDone: (refused: boolean) => void;
  onError: (message: string) => void;
}

export async function streamChat(
  payload: ChatRequestPayload,
  callbacks: StreamChatCallbacks
): Promise<void> {
  try {
    const res = await fetch(`${API_BASE}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok || !res.body) {
      throw new Error(`流式接口请求失败 (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      // SSE 每条完整事件以空行 \n\n 分隔
      const blocks = buffer.split("\n\n");
      // 最后一段可能还不完整，留在 buffer 里等下一包数据
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        const lines = block.split("\n");
        let eventName = "message";
        let dataLine = "";

        for (const line of lines) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }

        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);

        if (eventName === "sources") {
          callbacks.onSources(parsed.sources || []);
        } else if (eventName === "token") {
          callbacks.onToken(parsed.content || "");
        } else if (eventName === "done") {
          callbacks.onDone(Boolean(parsed.refused));
        }
      }
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : "网络请求异常，请确认后端 8000 端口已启动";
    callbacks.onError(msg);
  }
}
