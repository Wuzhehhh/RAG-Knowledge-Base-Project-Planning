/**
 * DocMind 前端 TypeScript 数据契约（与后端 backend/app/schemas.py 一一对应）
 */

export interface RetrievedChunk {
  chunk_id: string;
  doc_name: string;
  page: number;
  content: string;
  score: number;
  source_type: "vector" | "bm25" | "hybrid" | "rerank";
}

export interface DocumentItem {
  doc_name: string;
  chunk_count: number;
}

export interface DocsListResponse {
  total_docs: number;
  total_chunks: number;
  documents: DocumentItem[];
}

export interface UploadResponse {
  message: string;
  doc_name: string;
  pages: number;
  chunks_inserted: number;
  total_chunks: number;
}

export interface ChatRequestPayload {
  query: string;
  top_k: number;
  doc_filter: string | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: RetrievedChunk[];
  streaming?: boolean;
  refused?: boolean;
}
