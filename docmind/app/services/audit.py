"""Persistent JSONL audit logging service with strict tenant-scoped reads."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Literal
import uuid

from app.core.logging import request_id_ctx
from app.schemas.audit import AuditEntry, AuditEventType


class AuditService:
    """Thread-safe append-only audit log backed by JSONL on disk."""

    def __init__(self, log_path: Path) -> None:
        self._path = log_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        event_type: AuditEventType,
        username: str,
        tenant_id: str,
        role: str,
        query: str,
        retrieved_doc_ids: list[str] | None = None,
        retrieved_chunk_ids: list[str] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        status: Literal["success", "denied", "error"] = "success",
        request_id: str | None = None,
    ) -> AuditEntry:
        """Append an audit event record."""
        entry = AuditEntry(
            event_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc),
            event_type=event_type,
            username=username,
            tenant_id=tenant_id,
            role=role,
            query=query,
            retrieved_doc_ids=list(dict.fromkeys(retrieved_doc_ids or [])),
            retrieved_chunk_ids=list(dict.fromkeys(retrieved_chunk_ids or [])),
            tool_calls=tool_calls or [],
            status=status,
            request_id=request_id or request_id_ctx.get(),
        )
        line = entry.model_dump_json() + "\n"
        with self._lock:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(line)
        return entry

    def list_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
        event_type: AuditEventType | None = None,
    ) -> list[AuditEntry]:
        """Return newest-first audit entries strictly belonging to tenant_id."""
        if not tenant_id:
            return []
        with self._lock:
            if not self._path.exists():
                return []
            lines = self._path.read_text(encoding="utf-8").splitlines()

        entries: list[AuditEntry] = []
        for raw in reversed(lines):
            if not raw.strip():
                continue
            entry = AuditEntry.model_validate(json.loads(raw))
            if entry.tenant_id != tenant_id:
                continue
            if event_type is not None and entry.event_type != event_type:
                continue
            entries.append(entry)
            if len(entries) >= limit:
                break
        return entries
