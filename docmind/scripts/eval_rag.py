"""Lightweight retrieval evaluation script reporting hit-rate over 5 sample Q/A pairs.

Usage:
    python scripts/eval_rag.py
"""

from pathlib import Path
import sys
import tempfile

# Allow running directly as `python scripts/eval_rag.py` from docmind/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.chunking import chunk_pages  # noqa: E402
from app.services.embeddings import SentenceTransformerEmbeddingProvider  # noqa: E402
from app.services.loaders import ExtractedPage  # noqa: E402
from app.services.vectorstore import ChromaVectorStore, VectorChunk  # noqa: E402

SAMPLE_PAGES = [
    ExtractedPage(
        page=1,
        section="Executive Summary",
        text=(
            "DocMind Enterprise FY2026 Report.\n"
            "Annual recurring revenue (ARR) grew 42% year-over-year to $4,850,000 in FY2026.\n"
            "The company serves 310 enterprise customers across North America and Europe."
        ),
    ),
    ExtractedPage(
        page=2,
        section="Architecture",
        text=(
            "The retrieval subsystem uses BAAI/bge-small-en-v1.5 embeddings (384 dimensions) "
            "stored in ChromaDB with cosine distance.\n"
            "Documents are split into 800-character chunks with 150-character overlap."
        ),
    ),
    ExtractedPage(
        page=3,
        section="Limitations & Risks",
        text=(
            "Key limitations include: (1) scanned image-only PDFs require an external OCR pass, "
            "(2) Chroma single-node persistence does not support multi-region active replication, "
            "and (3) in-memory rate limiting resets on container restarts."
        ),
    ),
]

EVAL_QA_PAIRS = [
    {
        "question": "What was the annual recurring revenue in FY2026?",
        "expected_keywords": ["4,850,000", "42%"],
        "expected_page": 1,
    },
    {
        "question": "How many enterprise customers does the company serve?",
        "expected_keywords": ["310"],
        "expected_page": 1,
    },
    {
        "question": "Which embedding model and vector dimension are used?",
        "expected_keywords": ["bge-small-en-v1.5", "384"],
        "expected_page": 2,
    },
    {
        "question": "What chunk size and overlap are configured?",
        "expected_keywords": ["800", "150"],
        "expected_page": 2,
    },
    {
        "question": "What are the limitations for scanned PDFs and multi-region replication?",
        "expected_keywords": ["ocr", "multi-region"],
        "expected_page": 3,
    },
]


def main() -> int:
    print("Loading embedding model BAAI/bge-small-en-v1.5...")
    embedder = SentenceTransformerEmbeddingProvider("BAAI/bge-small-en-v1.5")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = ChromaVectorStore(persist_dir=Path(tmp) / "chroma", collection_name="eval_chunks")
        chunks = chunk_pages(SAMPLE_PAGES, chunk_size=800, chunk_overlap=150)
        vectors = embedder.embed_documents([c.text for c in chunks])
        store.add(
            [
                VectorChunk(
                    chunk_id=f"eval:{c.chunk_index}",
                    text=c.text,
                    embedding=vec,
                    metadata={
                        "doc_id": "eval",
                        "tenant_id": "eval",
                        "role_admin": True,
                        "role_manager": True,
                        "role_employee": True,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                    },
                )
                for c, vec in zip(chunks, vectors)
            ]
        )

        hits = 0
        top_k = 3
        print(f"\nEvaluating retrieval hit-rate@{top_k} across {len(EVAL_QA_PAIRS)} queries:\n")
        for idx, pair in enumerate(EVAL_QA_PAIRS, start=1):
            q_vec = embedder.embed_query(pair["question"])
            retrieved = store.query(q_vec, tenant_id="eval", role="admin", top_k=top_k)
            combined_text = " ".join(r.text.lower() for r in retrieved)
            matched_keywords = all(kw.lower() in combined_text for kw in pair["expected_keywords"])
            matched_page = any(r.metadata.get("page") == pair["expected_page"] for r in retrieved)
            hit = matched_keywords and matched_page
            hits += int(hit)
            top_score = retrieved[0].score if retrieved else 0.0
            status = "HIT " if hit else "MISS"
            print(f"  [{status}] Q{idx}: {pair['question']} (top_score={top_score:.3f})")

        hit_rate = hits / len(EVAL_QA_PAIRS)
        print(f"\nRetrieval Hit-Rate@{top_k}: {hits}/{len(EVAL_QA_PAIRS)} ({hit_rate:.0%})")
        return 0 if hit_rate >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
