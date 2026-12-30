"""Persistent JSON-backed registry for tenant- and role-scoped document metadata."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading

from app.schemas.auth import Role
from app.schemas.documents import DocumentInfo


class DocumentRegistry:
    """Thread-safe persistent store of ingested document metadata (deny-by-default on untagged)."""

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

    @staticmethod
    def _is_accessible(doc: DocumentInfo, tenant_id: str, role: Role) -> bool:
        # Untagged documents (missing tenant_id or empty allowed_roles) are denied by default.
        return bool(doc.tenant_id) and doc.tenant_id == tenant_id and role in doc.allowed_roles

    def add(self, doc: DocumentInfo) -> None:
        if not doc.tenant_id or not doc.allowed_roles:
            raise ValueError("Documents must carry tenant_id and non-empty allowed_roles.")
        with self._lock:
            self._records[doc.doc_id] = doc
            self._save()

    def get_for_tenant(self, doc_id: str, tenant_id: str) -> DocumentInfo | None:
        """Return doc only if it is tagged and belongs to tenant_id."""
        with self._lock:
            doc = self._records.get(doc_id)
            if doc is None or not doc.tenant_id or doc.tenant_id != tenant_id:
                return None
            return doc

    def get_for_user(self, doc_id: str, tenant_id: str, role: Role) -> DocumentInfo | None:
        """Return doc only if accessible to (tenant_id, role)."""
        with self._lock:
            doc = self._records.get(doc_id)
            if doc is None or not self._is_accessible(doc, tenant_id, role):
                return None
            return doc

    def find_by_hash(self, content_hash: str, *, tenant_id: str) -> DocumentInfo | None:
        """Scope hash deduplication strictly to the caller's tenant."""
        with self._lock:
            for doc in self._records.values():
                if doc.tenant_id == tenant_id and doc.content_hash == content_hash:
                    return doc
            return None

    def list_for_user(self, tenant_id: str, role: Role) -> list[DocumentInfo]:
        """List documents accessible to (tenant_id, role), newest first."""
        with self._lock:
            matching = [
                doc for doc in self._records.values() if self._is_accessible(doc, tenant_id, role)
            ]
            return sorted(
                matching,
                key=lambda d: d.uploaded_at or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )

    def delete_for_tenant(self, doc_id: str, tenant_id: str) -> DocumentInfo | None:
        with self._lock:
            doc = self._records.get(doc_id)
            if doc is None or not doc.tenant_id or doc.tenant_id != tenant_id:
                return None
            removed = self._records.pop(doc_id)
            self._save()
            return removed
