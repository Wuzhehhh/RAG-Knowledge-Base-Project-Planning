"""纯 Python 递归语义切片器（Chunker）—— 离线入库流水线的第 2 站。

为什么不按固定 300 字一刀切？
- 硬切会把一句话甚至一个关键数字从中间劈成两半，导致语义残缺、检索召回变差。

递归切片 + 重叠（Overlap）的思路：
1. 优先按大粒度分隔符切（先段落 \n\n → 再换行 \n → 再中文句号/问号 → 最后才兜底按字切）。
2. 把细碎的短段落合并成接近 chunk_size 的完整信息块。
3. 相邻两块之间保留 chunk_overlap 个字的重叠，防止关键答案刚好卡在切缝上。
"""
from app.schemas import DocumentChunk


DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", " ", ""]


def _split_text_recursively(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """按分隔符优先级把超长文本递归拆成不超过 chunk_size 的基础片段。"""
    if len(text) <= chunk_size:
        return [text]

    # 找到第一个在当前文本里实际出现过的分隔符
    chosen_sep = ""
    remaining_seps: list[str] = []
    for idx, sep in enumerate(separators):
        if sep == "":
            chosen_sep = ""
            remaining_seps = []
            break
        if sep in text:
            chosen_sep = sep
            remaining_seps = separators[idx + 1 :]
            break

    # 兜底情况：没有任何分隔符可用，只能按字符长度硬切
    if chosen_sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    raw_parts = text.split(chosen_sep)
    pieces: list[str] = []
    for i, part in enumerate(raw_parts):
        # 把切掉的句号/标点补回句子末尾，避免丢标点；换行符则留在拼接阶段处理
        if chosen_sep in {"。", "！", "？", "；"} and i < len(raw_parts) - 1:
            part = part + chosen_sep
        part = part.strip()
        if not part:
            continue

        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            # 这段还是太长，降一级分隔符继续递归拆分
            pieces.extend(_split_text_recursively(part, chunk_size, remaining_seps))

    return pieces


def _merge_with_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """把细碎片段打包成接近 chunk_size 的块，并在相邻块之间保留 overlap 重叠。"""
    if not pieces:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for piece in pieces:
        piece_len = len(piece)
        # 如果当前块加上新片段会超出 chunk_size，先把当前块封箱
        if current_parts and current_len + piece_len + 1 > chunk_size:
            chunk_text = "\n".join(current_parts).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # 取上一块末尾 chunk_overlap 个字符作为下一块的“衔接尾巴”
            if chunk_overlap > 0 and chunk_text:
                overlap_tail = chunk_text[-chunk_overlap:].strip()
                current_parts = [overlap_tail] if overlap_tail else []
                current_len = len(overlap_tail)
            else:
                current_parts = []
                current_len = 0

        current_parts.append(piece)
        current_len += piece_len + 1

    # 最后剩下的内容别忘了封箱
    if current_parts:
        last_chunk = "\n".join(current_parts).strip()
        if last_chunk:
            chunks.append(last_chunk)

    return chunks


def split_pages_to_chunks(
    pages: list[dict],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    """将 Loader 产出的按页文本列表，切分为标准 DocumentChunk 列表。"""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size，否则会产生死循环或无效重叠")

    all_chunks: list[DocumentChunk] = []

    for page_item in pages:
        doc_name = page_item["doc_name"]
        page_num = page_item["page"]
        text = page_item["text"]

        base_pieces = _split_text_recursively(text, chunk_size, DEFAULT_SEPARATORS)
        merged_texts = _merge_with_overlap(base_pieces, chunk_size, chunk_overlap)

        for idx, content in enumerate(merged_texts, start=1):
            chunk = DocumentChunk(
                chunk_id=f"{doc_name}_p{page_num}_c{idx}",
                doc_name=doc_name,
                page=page_num,
                content=content,
            )
            all_chunks.append(chunk)

    return all_chunks
