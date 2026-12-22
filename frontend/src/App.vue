<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from "vue";
import type { ChatMessage, DocumentItem, RetrievedChunk } from "./types/rag";
import {
  deleteDocument,
  fetchDocuments,
  streamChat,
  uploadDocument,
} from "./services/ragApi";

// 知识库状态
const documents = ref<DocumentItem[]>([]);
const totalDocs = ref(0);
const totalChunks = ref(0);
const selectedDocFilter = ref<string | null>(null);
const uploading = ref(false);
const uploadToast = ref<string>("");
const isDragging = ref(false);
const fileInputRef = ref<HTMLInputElement | null>(null);

// 对话状态
const messages = ref<ChatMessage[]>([]);
const queryInput = ref("");
const isStreaming = ref(false);
const chatListRef = ref<HTMLElement | null>(null);

// 溯源面板状态
const activeSources = ref<RetrievedChunk[]>([]);
const highlightedIndex = ref<number | null>(null);

const quickPrompts = [
  {
    tag: "精确编号 · BM25 亮点",
    text: "表单编号 ATT-09 是用来干什么的？最晚几点提交？",
  },
  {
    tag: "跨片段综合 · 溯源亮点",
    text: "入职 3 年的正式员工有几天年假？没休完会清零吗？",
  },
  {
    tag: "库外防幻觉 · 阈值拒答",
    text: "公司食堂每天中午提供哪些免费菜品？",
  },
];

const statusText = computed(() =>
  selectedDocFilter.value
    ? `仅检索：${selectedDocFilter.value}`
    : `全库检索（${totalDocs.value} 份文档 · ${totalChunks.value} 切片）`
);

async function loadDocs() {
  try {
    const res = await fetchDocuments();
    documents.value = res.documents;
    totalDocs.value = res.total_docs;
    totalChunks.value = res.total_chunks;
    if (
      selectedDocFilter.value &&
      !res.documents.some((d) => d.doc_name === selectedDocFilter.value)
    ) {
      selectedDocFilter.value = null;
    }
  } catch (err) {
    showToast(err instanceof Error ? err.message : "无法连接后端 8000 端口");
  }
}

function showToast(msg: string) {
  uploadToast.value = msg;
  window.setTimeout(() => {
    if (uploadToast.value === msg) uploadToast.value = "";
  }, 4000);
}

function triggerFilePick() {
  fileInputRef.value?.click();
}

async function handleFiles(fileList: FileList | null) {
  if (!fileList || fileList.length === 0) return;
  const file = fileList[0];
  uploading.value = true;
  uploadToast.value = `正在解析并向量化「${file.name}」...`;
  try {
    const res = await uploadDocument(file);
    showToast(`入库成功：${res.doc_name}（新增 ${res.chunks_inserted} 个切片）`);
    await loadDocs();
  } catch (err) {
    showToast(err instanceof Error ? err.message : "上传入库失败");
  } finally {
    uploading.value = false;
    if (fileInputRef.value) fileInputRef.value.value = "";
  }
}

function onDrop(e: DragEvent) {
  isDragging.value = false;
  handleFiles(e.dataTransfer?.files || null);
}

async function handleDeleteDoc(docName: string) {
  if (!window.confirm(`确定要从知识库中删除「${docName}」吗？`)) return;
  try {
    await deleteDocument(docName);
    showToast(`已删除：${docName}`);
    await loadDocs();
  } catch (err) {
    showToast(err instanceof Error ? err.message : "删除失败");
  }
}

function toggleDocFilter(docName: string) {
  selectedDocFilter.value = selectedDocFilter.value === docName ? null : docName;
}

function clearChat() {
  if (isStreaming.value) return;
  messages.value = [];
  activeSources.value = [];
  highlightedIndex.value = null;
}

async function scrollToBottom() {
  await nextTick();
  if (chatListRef.value) {
    chatListRef.value.scrollTop = chatListRef.value.scrollHeight;
  }
}

/**
 * 把回答正文按 [1]、[2] 拆分为纯文本段和可点击角标段，避免使用不安全的 v-html
 */
function parseAnswerSegments(
  text: string
): Array<{ type: "text"; value: string } | { type: "cite"; index: number }> {
  const segments: Array<
    { type: "text"; value: string } | { type: "cite"; index: number }
  > = [];
  const regex = /\[(\d+)\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ type: "text", value: text.slice(lastIndex, match.index) });
    }
    segments.push({ type: "cite", index: Number(match[1]) });
    lastIndex = regex.lastIndex;
  }
  if (lastIndex < text.length) {
    segments.push({ type: "text", value: text.slice(lastIndex) });
  }
  return segments;
}

function focusCitation(msg: ChatMessage, citationNumber: number) {
  if (!msg.sources || msg.sources.length === 0) return;
  activeSources.value = msg.sources;
  const targetIdx = citationNumber - 1;
  if (targetIdx < 0 || targetIdx >= msg.sources.length) return;
  highlightedIndex.value = targetIdx;

  nextTick(() => {
    const el = document.getElementById(`source-card-${targetIdx}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}

function selectMessageSources(msg: ChatMessage) {
  if (msg.sources && msg.sources.length > 0) {
    activeSources.value = msg.sources;
    highlightedIndex.value = null;
  }
}

async function sendQuestion(customText?: string) {
  const query = (customText ?? queryInput.value).trim();
  if (!query || isStreaming.value) return;

  queryInput.value = "";
  isStreaming.value = true;
  highlightedIndex.value = null;

  const userMsg: ChatMessage = {
    id: `u-${Date.now()}`,
    role: "user",
    content: query,
    sources: [],
  };
  const aiMsg: ChatMessage = {
    id: `a-${Date.now() + 1}`,
    role: "assistant",
    content: "",
    sources: [],
    streaming: true,
    refused: false,
  };

  messages.value.push(userMsg, aiMsg);
  await scrollToBottom();

  await streamChat(
    {
      query,
      top_k: 3,
      doc_filter: selectedDocFilter.value,
    },
    {
      onSources(sources) {
        aiMsg.sources = sources;
        activeSources.value = sources;
      },
      onToken(token) {
        aiMsg.content += token;
        scrollToBottom();
      },
      onDone(refused) {
        aiMsg.streaming = false;
        aiMsg.refused = refused;
        isStreaming.value = false;
        scrollToBottom();
      },
      onError(errMsg) {
        aiMsg.streaming = false;
        aiMsg.content = `请求异常：${errMsg}`;
        isStreaming.value = false;
      },
    }
  );
}

onMounted(() => {
  loadDocs();
});
</script>

<template>
  <div class="page-shell">
    <!-- 1. Apple 极细半透明毛玻璃导航栏 -->
    <header class="glass-nav">
      <div class="nav-inner">
        <div class="brand">
          <span class="brand-dot"></span>
          <span class="brand-name">DocMind</span>
          <span class="brand-sub">RAG Knowledge Studio</span>
        </div>

        <div class="nav-pills">
          <span class="pill pill-neutral">文档 {{ totalDocs }}</span>
          <span class="pill pill-neutral">切片 {{ totalChunks }}</span>
          <span class="pill pill-blue">Hybrid + Rerank</span>
        </div>

        <button
          class="btn-ghost"
          :disabled="isStreaming || messages.length === 0"
          @click="clearChat"
        >
          清空对话
        </button>
      </div>
    </header>

    <main class="main-container">
      <!-- 2. 顶部 Bento Grid 知识库管理概览 -->
      <section class="bento-grid">
        <!-- Bento 1：上传文档卡 -->
        <div
          class="bento-card upload-card"
          :class="{ dragging: isDragging }"
          @dragover.prevent="isDragging = true"
          @dragleave.prevent="isDragging = false"
          @drop.prevent="onDrop"
          @click="triggerFilePick"
        >
          <input
            ref="fileInputRef"
            type="file"
            accept=".pdf,.md,.markdown,.txt"
            class="hidden-input"
            @change="(e) => handleFiles((e.target as HTMLInputElement).files)"
          />
          <div class="card-eyebrow">INGESTION</div>
          <h2 class="card-title">上传知识文档</h2>
          <p class="card-desc">
            点击或拖拽 <strong>PDF / MD / TXT</strong>，自动递归切片并同步向量 + BM25 索引。
          </p>
          <div class="upload-footer">
            <span class="pill pill-blue-solid">
              {{ uploading ? "正在向量化入库..." : "+ 选择文件" }}
            </span>
            <span v-if="uploadToast" class="toast-inline">{{ uploadToast }}</span>
          </div>
        </div>

        <!-- Bento 2：已入库文档列表卡 -->
        <div class="bento-card docs-card">
          <div class="docs-header">
            <div>
              <div class="card-eyebrow">KNOWLEDGE BASE</div>
              <h2 class="card-title">知识库文档</h2>
            </div>
            <button
              v-if="selectedDocFilter"
              class="link-reset"
              @click="selectedDocFilter = null"
            >
              恢复全库检索
            </button>
          </div>

          <div v-if="documents.length === 0" class="empty-docs">
            暂无文档，请在左侧上传一份 PDF / Markdown 文件。
          </div>

          <div v-else class="doc-list">
            <div
              v-for="doc in documents"
              :key="doc.doc_name"
              class="doc-item"
              :class="{ active: selectedDocFilter === doc.doc_name }"
              @click="toggleDocFilter(doc.doc_name)"
            >
              <div class="doc-meta">
                <span class="doc-name" :title="doc.doc_name">{{ doc.doc_name }}</span>
                <span class="doc-chunks">{{ doc.chunk_count }} 切片</span>
              </div>
              <button
                class="btn-delete"
                title="删除文档"
                @click.stop="handleDeleteDoc(doc.doc_name)"
              >
                ×
              </button>
            </div>
          </div>
        </div>

        <!-- Bento 3：纯黑 Pro 引擎状态卡 -->
        <div class="bento-card pro-card">
          <div class="card-eyebrow pro-eyebrow">PIPELINE PRO</div>
          <div class="pro-metric">4-Stage</div>
          <p class="pro-desc">
            <code>bge-m3</code> 1024维向量 + <code>BM25</code> 精确词项 → <code>RRF</code> 融合 →
            <code>bge-reranker-v2-m3</code> 精排与低分阈值拒答。
          </p>
        </div>
      </section>

      <!-- 3. 主交互工作台：左流式对话 + 右可溯源原文高亮面板 -->
      <section class="workspace-grid">
        <!-- 左侧对话区 -->
        <div class="workspace-card chat-panel">
          <div class="panel-header">
            <div>
              <span class="panel-title">智能溯源问答</span>
              <span class="panel-sub">{{ statusText }}</span>
            </div>
            <span class="pill pill-green">SSE 流式已就绪</span>
          </div>

          <div ref="chatListRef" class="chat-body">
            <!-- 空态欢迎页 -->
            <div v-if="messages.length === 0" class="hero-empty">
              <div class="hero-eyebrow">DOCMIND INTELLIGENCE</div>
              <h1 class="hero-title">
                每一句回答，都有<span class="grad-text">原文可查</span>。
              </h1>
              <p class="hero-lead">
                点击回答中的蓝色 <strong>[1]</strong> 角标，右侧立即高亮定位原文出处与精排置信度。
              </p>

              <div class="quick-grid">
                <button
                  v-for="item in quickPrompts"
                  :key="item.text"
                  class="quick-card"
                  @click="sendQuestion(item.text)"
                >
                  <span class="quick-tag">{{ item.tag }}</span>
                  <span class="quick-text">{{ item.text }}</span>
                </button>
              </div>
            </div>

            <!-- 消息流 -->
            <div v-else class="msg-list">
              <div
                v-for="msg in messages"
                :key="msg.id"
                class="msg-row"
                :class="msg.role"
                @click="msg.role === 'assistant' && selectMessageSources(msg)"
              >
                <div class="msg-bubble" :class="msg.role">
                  <template v-if="msg.role === 'user'">
                    {{ msg.content }}
                  </template>
                  <template v-else>
                    <div class="assistant-content">
                      <template
                        v-for="(seg, idx) in parseAnswerSegments(msg.content)"
                        :key="idx"
                      >
                        <span v-if="seg.type === 'text'">{{ seg.value }}</span>
                        <button
                          v-else
                          class="cite-badge"
                          :class="{
                            active:
                              activeSources === msg.sources &&
                              highlightedIndex === seg.index - 1,
                          }"
                          @click.stop="focusCitation(msg, seg.index)"
                        >
                          [{{ seg.index }}]
                        </button>
                      </template>
                      <span v-if="msg.streaming" class="typing-cursor"></span>
                    </div>

                    <div v-if="!msg.streaming && msg.refused" class="refuse-tag">
                      已触发低分阈值防幻觉拦截 · 未编造任何内容
                    </div>
                    <div
                      v-else-if="!msg.streaming && msg.sources.length > 0"
                      class="sources-hint"
                    >
                      共命中 {{ msg.sources.length }} 条有效出处，点击角标查看原文 ›
                    </div>
                  </template>
                </div>
              </div>
            </div>
          </div>

          <!-- 底部大圆角输入框 -->
          <form class="chat-input-bar" @submit.prevent="sendQuestion()">
            <input
              v-model="queryInput"
              type="text"
              class="apple-input"
              placeholder="输入业务问题，例如：去成都出差酒店一晚最多报销多少钱？"
              :disabled="isStreaming"
            />
            <button
              type="submit"
              class="btn-send"
              :disabled="isStreaming || !queryInput.trim()"
            >
              {{ isStreaming ? "生成中..." : "发送" }}
            </button>
          </form>
        </div>

        <!-- 右侧引用溯源面板 -->
        <aside class="workspace-card evidence-panel">
          <div class="panel-header">
            <div>
              <span class="panel-title">原文溯源</span>
              <span class="panel-sub">Evidence Inspector</span>
            </div>
            <span class="pill pill-neutral">{{ activeSources.length }} 条</span>
          </div>

          <div v-if="activeSources.length === 0" class="evidence-empty">
            <div class="evidence-icon">§</div>
            <p class="evidence-empty-title">等待检索命中</p>
            <p class="evidence-empty-desc">
              发起提问后，这里会实时展示 Rerank 精排过滤后的有效原文切片；点击左侧
              <strong>[1]</strong> 角标即可高亮定位。
            </p>
          </div>

          <div v-else class="evidence-list">
            <article
              v-for="(src, idx) in activeSources"
              :id="`source-card-${idx}`"
              :key="src.chunk_id"
              class="evidence-card"
              :class="{ highlighted: highlightedIndex === idx }"
              @click="highlightedIndex = idx"
            >
              <div class="evidence-top">
                <span class="cite-index">[{{ idx + 1 }}]</span>
                <span class="evidence-doc" :title="src.doc_name">{{ src.doc_name }}</span>
                <span class="evidence-page">第 {{ src.page }} 页</span>
              </div>
              <p class="evidence-text">{{ src.content }}</p>
              <div class="evidence-footer">
                <span class="score-chip">
                  Rerank 置信度 {{ (src.score * 100).toFixed(1) }}%
                </span>
                <span class="chunk-id-text">{{ src.chunk_id }}</span>
              </div>
            </article>
          </div>
        </aside>
      </section>
    </main>
  </div>
</template>

<style scoped>
.page-shell {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

/* 1. 毛玻璃顶栏 */
.glass-nav {
  position: sticky;
  top: 0;
  z-index: 100;
  height: 52px;
  background: var(--apple-bg-glass-light);
  backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px);
  border-bottom: 1px solid var(--apple-border-light);
}

.nav-inner {
  max-width: 1280px;
  height: 100%;
  margin: 0 auto;
  padding: 0 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.brand-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--apple-blue);
  box-shadow: 0 0 12px rgba(0, 113, 227, 0.5);
}

.brand-name {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.02em;
}

.brand-sub {
  font-size: 12px;
  color: var(--apple-text-tertiary);
}

.nav-pills {
  display: flex;
  align-items: center;
  gap: 8px;
}

.pill {
  display: inline-flex;
  align-items: center;
  padding: 4px 12px;
  border-radius: var(--apple-radius-pill);
  font-size: 12px;
  font-weight: 500;
}

.pill-neutral {
  background: rgba(0, 0, 0, 0.05);
  color: var(--apple-text-secondary);
}

.pill-blue {
  background: var(--apple-blue-soft);
  color: var(--apple-blue);
}

.pill-blue-solid {
  background: var(--apple-blue);
  color: #ffffff;
  padding: 6px 14px;
}

.pill-green {
  background: var(--apple-green-soft);
  color: var(--apple-green-text);
}

.btn-ghost {
  background: transparent;
  border: 1px solid var(--apple-border-light);
  border-radius: var(--apple-radius-pill);
  padding: 6px 14px;
  font-size: 12px;
  color: var(--apple-text-primary);
  cursor: pointer;
  transition: all 0.25s var(--apple-ease);
}

.btn-ghost:hover:not(:disabled) {
  background: rgba(0, 0, 0, 0.04);
}

.btn-ghost:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

/* 主内容容器 */
.main-container {
  max-width: 1280px;
  width: 100%;
  margin: 0 auto;
  padding: 24px 24px 40px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

/* 2. Bento Grid */
.bento-grid {
  display: grid;
  grid-template-columns: 1.1fr 1.3fr 0.9fr;
  gap: 16px;
}

.bento-card {
  background: var(--apple-bg-white);
  border-radius: var(--apple-radius-card);
  padding: 22px 24px;
  box-shadow: var(--apple-shadow-soft);
  transition: transform 0.35s var(--apple-ease), box-shadow 0.35s var(--apple-ease);
}

.bento-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--apple-shadow-hover);
}

.card-eyebrow {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: var(--apple-text-tertiary);
  margin-bottom: 6px;
}

.card-title {
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin-bottom: 6px;
}

.card-desc {
  font-size: 13px;
  color: var(--apple-text-secondary);
  margin-bottom: 14px;
}

.upload-card {
  cursor: pointer;
  border: 1.5px dashed rgba(0, 113, 227, 0.22);
}

.upload-card.dragging {
  border-color: var(--apple-blue);
  background: rgba(0, 113, 227, 0.03);
}

.hidden-input {
  display: none;
}

.upload-footer {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.toast-inline {
  font-size: 12px;
  color: var(--apple-blue);
}

.docs-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 10px;
}

.link-reset {
  background: none;
  border: none;
  color: var(--apple-blue);
  font-size: 12px;
  cursor: pointer;
}

.empty-docs {
  font-size: 13px;
  color: var(--apple-text-tertiary);
  padding: 12px 0;
}

.doc-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 110px;
  overflow-y: auto;
}

.doc-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  border-radius: 12px;
  background: var(--apple-bg-gray);
  cursor: pointer;
  transition: all 0.2s var(--apple-ease);
}

.doc-item:hover {
  background: rgba(0, 113, 227, 0.07);
}

.doc-item.active {
  background: var(--apple-blue-soft);
  box-shadow: inset 0 0 0 1.5px var(--apple-blue);
}

.doc-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.doc-name {
  font-size: 13px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.doc-chunks {
  font-size: 11px;
  color: var(--apple-text-secondary);
  flex-shrink: 0;
}

.btn-delete {
  border: none;
  background: transparent;
  color: var(--apple-text-tertiary);
  font-size: 16px;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  cursor: pointer;
  flex-shrink: 0;
}

.btn-delete:hover {
  background: var(--apple-red-soft);
  color: var(--apple-red-text);
}

/* 纯黑 Pro 展示卡 */
.pro-card {
  background: var(--apple-bg-dark-card);
  color: var(--apple-text-dark-primary);
  position: relative;
  overflow: hidden;
}

.pro-card::after {
  content: "";
  position: absolute;
  top: -40px;
  right: -40px;
  width: 150px;
  height: 150px;
  background: radial-gradient(circle, rgba(41, 151, 255, 0.28), transparent 70%);
  pointer-events: none;
}

.pro-eyebrow {
  color: #2997ff;
}

.pro-metric {
  font-size: 30px;
  font-weight: 700;
  letter-spacing: -0.03em;
  background: linear-gradient(180deg, #ffffff 0%, #9ca3af 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  margin-bottom: 6px;
}

.pro-desc {
  font-size: 12px;
  color: var(--apple-text-dark-secondary);
  line-height: 1.6;
}

.pro-desc code {
  color: #f5f5f7;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

/* 3. 主工作台双栏 */
.workspace-grid {
  display: grid;
  grid-template-columns: 1.45fr 1fr;
  gap: 16px;
  height: calc(100vh - 285px);
  min-height: 480px;
}

.workspace-card {
  background: var(--apple-bg-white);
  border-radius: var(--apple-radius-card);
  box-shadow: var(--apple-shadow-soft);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.panel-header {
  padding: 16px 22px;
  border-bottom: 1px solid var(--apple-border-light);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.panel-title {
  font-size: 15px;
  font-weight: 700;
  margin-right: 10px;
}

.panel-sub {
  font-size: 12px;
  color: var(--apple-text-tertiary);
}

/* 对话区 */
.chat-body {
  flex: 1;
  overflow-y: auto;
  padding: 24px 22px;
}

.hero-empty {
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  text-align: center;
  padding: 16px;
}

.hero-eyebrow {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.08em;
  color: var(--apple-text-tertiary);
  margin-bottom: 10px;
}

.hero-title {
  font-size: clamp(26px, 3vw, 36px);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
  margin-bottom: 10px;
}

.grad-text {
  background: var(--apple-grad-ai);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero-lead {
  font-size: 14px;
  color: var(--apple-text-secondary);
  max-width: 460px;
  margin-bottom: 24px;
}

.quick-grid {
  width: 100%;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}

.quick-card {
  text-align: left;
  background: var(--apple-bg-gray);
  border: none;
  border-radius: var(--apple-radius-md);
  padding: 14px;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 6px;
  transition: all 0.25s var(--apple-ease);
}

.quick-card:hover {
  transform: translateY(-2px);
  background: #ececf0;
}

.quick-tag {
  font-size: 11px;
  font-weight: 600;
  color: var(--apple-blue);
}

.quick-text {
  font-size: 13px;
  color: var(--apple-text-primary);
  line-height: 1.4;
}

/* 消息气泡 */
.msg-list {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.msg-row {
  display: flex;
}

.msg-row.user {
  justify-content: flex-end;
}

.msg-row.assistant {
  justify-content: flex-start;
}

.msg-bubble {
  max-width: 86%;
  padding: 13px 17px;
  border-radius: 18px;
  font-size: 15px;
  line-height: 1.65;
  white-space: pre-wrap;
  word-break: break-word;
}

.msg-bubble.user {
  background: var(--apple-blue);
  color: #ffffff;
  border-bottom-right-radius: 6px;
}

.msg-bubble.assistant {
  background: var(--apple-bg-gray);
  color: var(--apple-text-primary);
  border-bottom-left-radius: 6px;
  cursor: pointer;
}

.cite-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin: 0 2px;
  padding: 1px 7px;
  border: none;
  border-radius: var(--apple-radius-pill);
  background: var(--apple-blue-soft);
  color: var(--apple-blue);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  vertical-align: baseline;
  transition: all 0.2s var(--apple-ease);
}

.cite-badge:hover,
.cite-badge.active {
  background: var(--apple-blue);
  color: #ffffff;
  transform: scale(1.06);
}

.typing-cursor {
  display: inline-block;
  width: 7px;
  height: 16px;
  background: var(--apple-blue);
  margin-left: 3px;
  border-radius: 2px;
  vertical-align: middle;
  animation: blink 0.9s infinite;
}

@keyframes blink {
  0%,
  50% {
    opacity: 1;
  }
  51%,
  100% {
    opacity: 0;
  }
}

.refuse-tag {
  margin-top: 10px;
  font-size: 12px;
  color: var(--apple-text-secondary);
  background: rgba(0, 0, 0, 0.05);
  display: inline-block;
  padding: 3px 10px;
  border-radius: var(--apple-radius-pill);
}

.sources-hint {
  margin-top: 8px;
  font-size: 12px;
  color: var(--apple-blue);
}

/* 输入栏 */
.chat-input-bar {
  padding: 14px 18px;
  border-top: 1px solid var(--apple-border-light);
  display: flex;
  gap: 10px;
  background: var(--apple-bg-white);
}

.apple-input {
  flex: 1;
  height: 44px;
  padding: 0 16px;
  border-radius: var(--apple-radius-md);
  border: 1px solid rgba(0, 0, 0, 0.12);
  font-size: 14px;
  outline: none;
  transition: box-shadow 0.2s var(--apple-ease), border-color 0.2s var(--apple-ease);
}

.apple-input:focus {
  border-color: var(--apple-blue);
  box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.15);
}

.btn-send {
  height: 44px;
  padding: 0 22px;
  border: none;
  border-radius: var(--apple-radius-pill);
  background: var(--apple-blue);
  color: #ffffff;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s var(--apple-ease);
}

.btn-send:hover:not(:disabled) {
  background: var(--apple-blue-hover);
  transform: scale(1.02);
}

.btn-send:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

/* 右侧溯源面板 */
.evidence-empty {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 28px;
  color: var(--apple-text-secondary);
}

.evidence-icon {
  width: 48px;
  height: 48px;
  border-radius: 14px;
  background: var(--apple-bg-gray);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 22px;
  color: var(--apple-text-tertiary);
  margin-bottom: 12px;
}

.evidence-empty-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--apple-text-primary);
  margin-bottom: 6px;
}

.evidence-empty-desc {
  font-size: 13px;
  max-width: 260px;
}

.evidence-list {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.evidence-card {
  padding: 16px;
  border-radius: var(--apple-radius-md);
  background: var(--apple-bg-gray);
  border: 1.5px solid transparent;
  cursor: pointer;
  transition: all 0.3s var(--apple-ease);
}

.evidence-card:hover {
  background: #efeff3;
}

.evidence-card.highlighted {
  background: #ffffff;
  border-color: var(--apple-blue);
  box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.14), var(--apple-shadow-hover);
}

.evidence-top {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.cite-index {
  font-size: 12px;
  font-weight: 700;
  color: #ffffff;
  background: var(--apple-blue);
  padding: 2px 8px;
  border-radius: var(--apple-radius-pill);
}

.evidence-doc {
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  flex: 1;
}

.evidence-page {
  font-size: 11px;
  color: var(--apple-text-tertiary);
  flex-shrink: 0;
}

.evidence-text {
  font-size: 13px;
  color: var(--apple-text-primary);
  line-height: 1.65;
  white-space: pre-wrap;
  margin-bottom: 10px;
}

.evidence-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.score-chip {
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: var(--apple-radius-pill);
  background: var(--apple-green-soft);
  color: var(--apple-green-text);
}

.chunk-id-text {
  font-size: 11px;
  color: var(--apple-text-tertiary);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

@media (max-width: 960px) {
  .bento-grid,
  .workspace-grid,
  .quick-grid {
    grid-template-columns: 1fr;
    height: auto;
  }
}
</style>
