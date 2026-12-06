"""Text extraction for PDF / DOCX / TXT resumes and Hugging Face dataset rows."""

import io
import re
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class ExtractionError(ValueError):
    pass


def clean_text(text: str, max_chars: int | None = None) -> str:
    """Strip null bytes / control chars, normalise whitespace, apply a size guard."""
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars]
    return text


def extract_pdf(data: bytes) -> str:
    import pymupdf

    parts: list[str] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            # blocks: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (round(b[1], 1), b[0]))
            parts.extend(b[4] for b in blocks)
    return "\n".join(parts)


def extract_docx(data: bytes) -> str:
    import docx  # python-docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    # Skills are frequently laid out in tables; don't lose them.
    for table in document.tables:
        for row in table.rows:
            seen: set[int] = set()
            cells = []
            for cell in row.cells:
                if id(cell._tc) in seen:  # merged cells repeat
                    continue
                seen.add(id(cell._tc))
                if cell.text.strip():
                    cells.append(cell.text.strip())
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_text(filename: str, data: bytes, max_chars: int | None = None) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    try:
        if ext == ".pdf":
            raw = extract_pdf(data)
        elif ext == ".docx":
            raw = extract_docx(data)
        else:
            raw = data.decode("utf-8", errors="replace")
    except ExtractionError:
        raise
    except Exception as exc:  # corrupt / encrypted files
        raise ExtractionError(f"Could not read {ext} file: {exc}") from exc

    text = clean_text(raw, max_chars)
    if len(text) < 30:
        raise ExtractionError("Extracted text is empty or too short (scanned/image-only document?)")
    return text


# Column names seen in public resume datasets, most specific first.
_HF_TEXT_COLUMNS = ("resume_text", "Resume_str", "Resume", "resume", "text", "Text", "content", "cv")


def pick_text_column(row: dict) -> str | None:
    for col in _HF_TEXT_COLUMNS:
        if isinstance(row.get(col), str) and row[col].strip():
            return col
    # Fallback: the longest string-valued column
    str_cols = [(k, v) for k, v in row.items() if isinstance(v, str)]
    if not str_cols:
        return None
    return max(str_cols, key=lambda kv: len(kv[1]))[0]


def _row_text(row: dict, max_chars: int | None, token: str | None = None) -> str | None:
    """Text from a dataset row: a text column, or an undecoded file column ({'bytes', 'path'})."""
    for value in row.values():
        if isinstance(value, dict) and (value.get("bytes") or value.get("path")):
            name = value.get("path") or "resume.pdf"
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                name += ".pdf"
            try:
                data = value.get("bytes")
                if not data:  # streamed file columns reference the file by hf:// path
                    from huggingface_hub import HfFileSystem

                    data = HfFileSystem(token=token).read_bytes(name.removeprefix("hf://"))
                return extract_text(name, data, max_chars)
            except (ExtractionError, OSError):
                return None
    col = pick_text_column(row)
    return clean_text(row[col], max_chars) if col else None


def load_hf_resumes(
    dataset_name: str, limit: int, split: str = "train", token: str | None = None, max_chars: int | None = None
) -> list[dict]:
    """Return [{'index', 'text', 'category'}] from a Hugging Face resume dataset.

    Streams only the first `limit` rows. File columns (e.g. PDF datasets such as
    LithiVR/Resumes) are left undecoded and extracted with PyMuPDF / python-docx.
    Gated datasets need `HF_TOKEN` and accepted terms on the dataset page.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split, streaming=True, token=token).decode(False)
    rows: list[dict] = []
    for i, row in enumerate(ds.take(limit)):
        text = _row_text(row, max_chars, token)
        if not text or len(text) < 30:
            continue
        category = row.get("Category") or row.get("category") or row.get("label")
        rows.append({"index": i, "text": text, "category": str(category) if category is not None else None})
    return rows
