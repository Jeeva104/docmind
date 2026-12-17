"""Persistent JSON-backed registry for uploaded document metadata."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading

from app.schemas.documents import DocumentInfo


class DocumentRegistry:
    """Thread-safe persistent store of ingested document metadata."""

    def __init__(self, registry_path: Path) -> None:
        self._path = registry_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: dict[str, DocumentInfo] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        raw = self._path.read_text(encoding="utf-8")
        if not raw.strip():
            return
        data = json.loads(raw)
        for item in data:
            doc = DocumentInfo.model_validate(item)
            self._records[doc.doc_id] = doc

    def _save(self) -> None:
        payload = [doc.model_dump(mode="json") for doc in self._records.values()]
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self._path)

    def add(self, doc: DocumentInfo) -> None:
        with self._lock:
            self._records[doc.doc_id] = doc
            self._save()

    def get(self, doc_id: str) -> DocumentInfo | None:
        with self._lock:
            return self._records.get(doc_id)

    def find_by_hash(self, content_hash: str) -> DocumentInfo | None:
        with self._lock:
            for doc in self._records.values():
                if doc.content_hash == content_hash:
                    return doc
            return None

    def list_all(self) -> list[DocumentInfo]:
        with self._lock:
            return sorted(
                self._records.values(),
                key=lambda d: d.uploaded_at or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )

    def delete(self, doc_id: str) -> DocumentInfo | None:
        with self._lock:
            removed = self._records.pop(doc_id, None)
            if removed is not None:
                self._save()
            return removed
