
"""Create a realistic 3-page sample PDF report for testing and verification.

Usage:
    python scripts/create_sample_report.py [output_path]
"""

from pathlib import Path
import sys

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def create_report(output_path: Path) -> Path:
    pages = [
        [
            "DocMind FY2026 Enterprise Operations & Financial Report",
            "Prepared by: Finance & AI Platform Engineering",
            "Reporting Period: January 1, 2026 - December 31, 2026",
            "",
            "1. Executive Financial Summary",
            "Total annual revenue: $2,450,000 across all enterprise subscriptions.",
            "Enterprise customer count reached 185 active organizations worldwide.",
            "Annual operating margin improved to 28.4% following local model inference.",
            "Q4 cloud infrastructure expenditure totaled $142,000.",
        ],
        [
            "2. Retrieval & Platform Architecture",
            "The semantic retrieval pipeline uses BAAI/bge-small-en-v1.5 (384 dimensions).",
            "Documents are split recursively into 800-character chunks with 150-character overlap.",
            "Vector embeddings and chunk metadata are persisted locally in ChromaDB.",
            "Primary LLM orchestration runs on Google Gemini 2.5 Flash via native function calling.",
            "Average end-to-end RAG retrieval latency measured 38 milliseconds at p95.",
        ],
        [
            "3. Known System Limitations",
            "Scanned image-only PDFs without an embedded text layer require external OCR preprocessing.",
            "Single-node ChromaDB persistence does not replicate across multiple availability zones.",
            "In-memory conversation history and rate-limit counters reset upon server restart.",
            "Dense-only vector search can underperform on exact legacy SKU identifiers.",
        ],
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    for lines in pages:
        y = 740
        for line in lines:
            c.drawString(54, y, line)
            y -= 20
        c.showPage()
    c.save()
    return output_path


if __name__ == "__main__":
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("tests/fixtures/sample_report.pdf")
    )
    created = create_report(target)
    print(f"Created sample PDF at: {created.resolve()}")
