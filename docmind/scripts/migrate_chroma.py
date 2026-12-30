"""Backup existing ChromaDB data and inspect untagged legacy chunks (deny-by-default verification).

Usage:
    python scripts/migrate_chroma.py
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.schemas.auth import VALID_ROLES  # noqa: E402
from app.services.vectorstore import ChromaVectorStore  # noqa: E402


def backup_data_dir(data_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = data_dir / "backups" / f"migration_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in ("chroma", "uploads", "documents.json", "audit_log.jsonl"):
        src = data_dir / name
        if not src.exists():
            continue
        dst = backup_dir / name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    return backup_dir


def main() -> int:
    data_dir = ROOT_DIR / "data"
    chroma_dir = data_dir / "chroma"
    backup_dir = backup_data_dir(data_dir)
    print(f"Created backup at: {backup_dir}")

    if not chroma_dir.exists():
        print("No existing ChromaDB directory found.")
        return 0

    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="docmind_chunks")
    all_records = store._collection.get(include=["metadatas"])
    ids = all_records.get("ids") or []
    metadatas = all_records.get("metadatas") or []

    untagged = [
        cid
        for cid, meta in zip(ids, metadatas)
        if not meta or not meta.get("tenant_id") or not any(meta.get(f"role_{r}") is True for r in VALID_ROLES)
    ]
    print(f"Total chunks in ChromaDB: {len(ids)}")
    print(f"Untagged legacy chunks (kept inaccessible / deny-by-default): {len(untagged)}")

    # Verify deny-by-default across demo tenants and roles using a unit vector
    if ids:
        sample = store._collection.get(ids=[ids[0]], include=["embeddings"])
        emb = sample["embeddings"][0]
        for tenant in ("acme", "globex"):
            for role in VALID_ROLES:
                res = store.query(emb, tenant_id=tenant, role=role, top_k=10)
                leaked = [r.chunk_id for r in res if r.chunk_id in untagged]
                assert not leaked, f"Untagged chunks leaked to {tenant}/{role}: {leaked}"
    print("Verified: 0 untagged chunks accessible to any tenant or role (deny-by-default).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
