"""Text extraction and chunking for RAG document ingestion (pdf/docx/md/txt).
Pure functions -- storage lives in app/memory/vector_store.py."""

from pathlib import Path


def extract_text_from_file(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF support requires: pip install pypdf")
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        try:
            import docx
        except ImportError:
            raise RuntimeError("DOCX support requires: pip install python-docx")
        document = docx.Document(path)
        return "\n".join(p.text for p in document.paragraphs)
    if ext in {".md", ".markdown", ".txt"}:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    raise RuntimeError(f"Unsupported document type: {ext}")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    chunks = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
    return chunks
