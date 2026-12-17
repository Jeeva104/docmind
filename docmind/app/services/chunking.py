"""Recursive text chunking preserving page and section metadata."""

from dataclasses import dataclass
import re

from app.services.loaders import ExtractedPage

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    ", ",
    " ",
    "",
)

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")


@dataclass(slots=True)
class TextChunk:
    """A single chunk produced from a document with provenance metadata."""

    text: str
    page: int
    chunk_index: int
    section: str | None = None


def clean_text(text: str) -> str:
    """Normalize line endings, remove null bytes, and collapse excessive blank lines."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Split text recursively until every piece is at most chunk_size characters."""
    if len(text) <= chunk_size:
        return [text] if text else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    if sep not in text:
        return _split_recursive(text, chunk_size, remaining_seps)

    parts = text.split(sep)
    pieces: list[str] = []
    for idx, part in enumerate(parts):
        # Re-attach separator to preserve sentence punctuation / spacing
        segment = part if idx == len(parts) - 1 else f"{part}{sep}"
        if not segment:
            continue
        if len(segment) <= chunk_size:
            pieces.append(segment)
        else:
            pieces.extend(_split_recursive(segment, chunk_size, remaining_seps))
    return pieces


def _merge_with_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Merge small segments into chunks up to chunk_size, carrying overlap between chunks."""
    if not pieces:
        return []

    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if not current:
            current = piece
            continue

        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            stripped = current.strip()
            if stripped:
                chunks.append(stripped)

            if chunk_overlap > 0:
                overlap_tail = current[-chunk_overlap:]
                # Avoid cutting mid-word if there's a space nearby
                first_space = overlap_tail.find(" ")
                if 0 < first_space < len(overlap_tail) // 2:
                    overlap_tail = overlap_tail[first_space + 1 :]
                if len(overlap_tail) + len(piece) <= chunk_size:
                    current = overlap_tail + piece
                else:
                    current = piece
            else:
                current = piece

    final = current.strip()
    if final:
        chunks.append(final)
    return chunks


def _detect_section(text: str, current_section: str | None) -> str | None:
    """Extract the most recent markdown heading if present in a text block."""
    latest = current_section
    for line in text.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            latest = match.group(2).strip()
    return latest


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk extracted document pages while retaining page and section metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    result: list[TextChunk] = []
    chunk_index = 0
    active_section: str | None = None

    for page_item in pages:
        cleaned = clean_text(page_item.text)
        if not cleaned:
            continue
        if page_item.section:
            active_section = page_item.section

        pieces = _split_recursive(cleaned, chunk_size, DEFAULT_SEPARATORS)
        merged = _merge_with_overlap(pieces, chunk_size, chunk_overlap)

        for chunk_text in merged:
            active_section = _detect_section(chunk_text, active_section)
            result.append(
                TextChunk(
                    text=chunk_text,
                    page=page_item.page,
                    chunk_index=chunk_index,
                    section=active_section,
                )
            )
            chunk_index += 1

    return result
