"""Document loaders for PDF, DOCX, TXT, and Markdown files."""

from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import UnsupportedMediaTypeError, ValidationError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})


@dataclass(slots=True)
class ExtractedPage:
    """Extracted text for a logical page or section of a document."""

    page: int
    text: str
    section: str | None = None


def load_document(file_path: Path) -> list[ExtractedPage]:
    """Load text pages from a supported file on disk."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    if ext == ".pdf":
        return _load_pdf(file_path)
    if ext == ".docx":
        return _load_docx(file_path)
    return _load_text(file_path)


def _load_pdf(file_path: Path) -> list[ExtractedPage]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ValidationError(f"Failed to parse PDF '{file_path.name}': {exc}") from exc

    pages: list[ExtractedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(ExtractedPage(page=idx, text=text))
    return pages


def _load_docx(file_path: Path) -> list[ExtractedPage]:
    import docx

    try:
        document = docx.Document(str(file_path))
    except Exception as exc:
        raise ValidationError(f"Failed to parse DOCX '{file_path.name}': {exc}") from exc

    blocks: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            blocks.append(f"## {text}")
        else:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    combined = "\n\n".join(blocks)
    return [ExtractedPage(page=1, text=combined)] if combined.strip() else []


def _load_text(file_path: Path) -> list[ExtractedPage]:
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = file_path.read_text(encoding="latin-1")
    except Exception as exc:
        raise ValidationError(f"Failed to read file '{file_path.name}': {exc}") from exc

    return [ExtractedPage(page=1, text=content)] if content.strip() else []
