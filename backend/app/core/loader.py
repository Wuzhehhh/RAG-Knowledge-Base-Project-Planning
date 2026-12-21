"""文档解析器（Loader）—— 离线入库流水线的第 1 站。

作用：把磁盘上的 PDF / Markdown / TXT 文件，统一读成带“文件名 + 页码 + 纯文本”的标准字典列表，
方便下游切片器（Chunker）在不关心文件格式的情况下统一处理。
"""
import re
from pathlib import Path
from pypdf import PdfReader


def _clean_text(text: str) -> str:
    """清理文本中的多余空白，同时保留段落换行结构。"""
    # 把 Windows 换行 \r\n 统一成 \n
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 把 3 个及以上连续空行压成 2 个（保留段落分隔，去掉大段无意义空白）
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 去掉每行首尾多余空格
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def load_document(file_path: str | Path) -> list[dict]:
    """根据文件后缀解析文档，返回按页组织的文本列表。

    返回格式：
        [
            {"doc_name": "员工手册.pdf", "page": 1, "text": "..."},
            {"doc_name": "员工手册.pdf", "page": 2, "text": "..."},
        ]
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到文档文件: {path}")

    suffix = path.suffix.lower()
    doc_name = path.name
    pages: list[dict] = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = _clean_text(raw_text)
            if cleaned:
                pages.append({
                    "doc_name": doc_name,
                    "page": page_idx,
                    "text": cleaned,
                })
    elif suffix in {".md", ".markdown", ".txt"}:
        raw_text = path.read_text(encoding="utf-8")
        cleaned = _clean_text(raw_text)
        if cleaned:
            # Markdown / TXT 没有物理页码，默认记为第 1 页
            pages.append({
                "doc_name": doc_name,
                "page": 1,
                "text": cleaned,
            })
    else:
        raise ValueError(f"暂不支持的文件格式: {suffix}（当前支持 .pdf / .md / .txt）")

    return pages
