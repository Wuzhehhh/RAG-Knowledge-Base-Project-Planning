"""知识库文档管理路由（/api/docs）—— 前台服务员 1。

职责：只做 HTTP 参数校验、文件保存与状态码返回，具体入库逻辑全部委托给 RAGService。
"""
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.rag_service import UPLOADS_DIR, get_rag_service

router = APIRouter(prefix="/api/docs", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@router.get("", summary="获取知识库文档列表")
def list_documents():
    service = get_rag_service()
    return service.list_documents()


@router.post("/upload", summary="上传文档并自动解析切片入库")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    # 只取纯文件名，防止路径穿越攻击（如 ../../etc/passwd）
    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式 {suffix}，仅支持 .pdf / .md / .txt",
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOADS_DIR / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的文件为空")

    save_path.write_bytes(content)

    try:
        service = get_rag_service()
        result = service.ingest_file(save_path)
        return {"message": "文档入库成功", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文档入库失败: {exc}") from exc


@router.delete("/{doc_name}", summary="删除指定文档及其全部索引")
def delete_document(doc_name: str):
    service = get_rag_service()
    try:
        result = service.delete_document(doc_name)
        return {"message": "文档删除成功", **result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
