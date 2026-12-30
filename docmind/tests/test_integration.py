"""End-to-end API integration tests with JWT auth, mocked LLM, and deterministic embeddings."""

from pathlib import Path

from httpx import ASGITransport, AsyncClient
import pytest

from app.main import create_app
from app.schemas.auth import AuthenticatedUser
from app.services.llm import LLMResponse, ToolCallRequest
from app.services.tools.base import ToolContext
from tests.conftest import (
    FakeEmbeddingProvider,
    FakeLLMProvider,
    InMemoryVectorStore,
    login_as,
    make_sample_pdf,
)


@pytest.mark.asyncio
async def test_upload_rag_query_citations_and_delete(test_settings, tmp_path: Path):
    pdf_path = make_sample_pdf(
        tmp_path / "annual_report.pdf",
        pages=[
            "DocMind Annual Financial Report 2026.\nTotal revenue for the year was 250000 dollars.",
            "System Limitations:\nCurrent latency increases when indexing scanned images without OCR.",
        ],
    )

    fake_llm = FakeLLMProvider(
        generate_responses=[
            "Total revenue was 250000 dollars [annual_report.pdf, p. 1].",
            "annual_report.pdf system limitations",
            "Latency increases for scanned images without OCR [annual_report.pdf, p. 2].",
        ]
    )
    vector_store = InMemoryVectorStore()
    app = create_app(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=vector_store,
        llm_provider=fake_llm,
    )

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await login_as(client, "acme-admin", "AcmeAdmin!2026")

            # 1. Health check
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # 2. Upload PDF
            with pdf_path.open("rb") as f:
                upload_res = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[("files", ("annual_report.pdf", f, "application/pdf"))],
                )
            assert upload_res.status_code == 200
            uploaded = upload_res.json()["documents"][0]
            assert uploaded["status"] == "ingested"
            assert uploaded["tenant_id"] == "acme"
            assert uploaded["chunk_count"] >= 2
            doc_id = uploaded["doc_id"]

            # 3. Duplicate upload is deduplicated within same tenant
            with pdf_path.open("rb") as f:
                dup_res = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[("files", ("annual_report.pdf", f, "application/pdf"))],
                )
            assert dup_res.status_code == 200
            assert dup_res.json()["documents"][0]["status"] == "duplicate"

            # 4. List documents
            list_res = await client.get("/documents", headers=headers)
            assert list_res.status_code == 200
            assert list_res.json()["total"] == 1

            # 5. RAG query returns grounded answer + sources
            chat_res = await client.post(
                "/chat",
                headers=headers,
                json={"question": "What was the total revenue?", "top_k": 3},
            )
            assert chat_res.status_code == 200
            body = chat_res.json()
            assert "250000" in body["answer"]
            assert len(body["sources"]) >= 1
            assert body["sources"][0]["filename"] == "annual_report.pdf"
            session_id = body["session_id"]

            # 6. Follow-up query triggers query rewriting using session memory
            followup_res = await client.post(
                "/chat",
                headers=headers,
                json={"question": "What about its limitations?", "session_id": session_id},
            )
            assert followup_res.status_code == 200
            assert "OCR" in followup_res.json()["answer"]

            # 7. Streaming SSE endpoint
            stream_res = await client.post(
                "/chat/stream",
                headers=headers,
                json={"question": "What was total revenue?"},
            )
            assert stream_res.status_code == 200
            assert "event: sources" in stream_res.text
            assert "event: token" in stream_res.text
            assert "event: done" in stream_res.text

            # 8. Delete removes file and vectors
            del_res = await client.delete(f"/documents/{doc_id}", headers=headers)
            assert del_res.status_code == 200
            assert del_res.json()["deleted"] is True
            assert del_res.json()["chunks_removed"] >= 2
            assert vector_store.get_by_doc_id(doc_id, tenant_id="acme", role="admin") == []

            # Subsequent query has no vectors left
            empty_chat = await client.post(
                "/chat",
                headers=headers,
                json={"question": "What was the total revenue?"},
            )
            assert empty_chat.status_code == 200
            assert empty_chat.json()["sources"] == []
            assert "could not find" in empty_chat.json()["answer"].lower()


@pytest.mark.asyncio
async def test_agent_executes_multiple_tools_and_terminates(test_settings, tmp_path: Path):
    doc_path = tmp_path / "q4.txt"
    doc_path.write_text("Q4 Project Budget Report\nThe total project cost is 50000 USD.", encoding="utf-8")

    fake_llm = FakeLLMProvider(
        tool_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        name="search_documents",
                        args={"query": "total project cost", "top_k": 3},
                    ),
                    ToolCallRequest(
                        id="c2",
                        name="get_current_datetime",
                        args={"timezone": "UTC"},
                    ),
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c3",
                        name="calculator",
                        args={"expression": "0.18 * 50000"},
                    )
                ]
            ),
            LLMResponse(
                text="18% of the 50,000 USD total is 9,000 USD [q4.txt, p. 1], checked today."
            ),
        ]
    )

    app = create_app(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=InMemoryVectorStore(),
        llm_provider=fake_llm,
    )

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await login_as(client, "acme-manager", "AcmeManager!2026")
            with doc_path.open("rb") as f:
                up = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[("files", ("q4.txt", f, "text/plain"))],
                )
            assert up.status_code == 200

            res = await client.post(
                "/agent/chat",
                headers=headers,
                json={"message": "What is 18% of the total mentioned in the report, and what's today's date?"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["iterations"] == 3
            assert [s["tool"] for s in data["steps"]] == [
                "search_documents",
                "get_current_datetime",
                "calculator",
            ]
            assert all(s["success"] is True for s in data["steps"])
            assert "9000" in data["steps"][2]["result_preview"]
            assert "9,000" in data["answer"]


@pytest.mark.asyncio
async def test_summarize_document_tool_map_reduce(test_settings, tmp_path: Path):
    doc_path = tmp_path / "policy.md"
    doc_path.write_text("# Remote Policy\n\nEmployees may work remotely up to 3 days per week.", encoding="utf-8")

    fake_llm = FakeLLMProvider(
        generate_responses=["Summary: Remote work allowed up to 3 days weekly."],
        tool_responses=[
            LLMResponse(tool_calls=[ToolCallRequest(id="c1", name="list_documents", args={})]),
        ],
    )
    app = create_app(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=InMemoryVectorStore(),
        llm_provider=fake_llm,
    )

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await login_as(client, "acme-admin", "AcmeAdmin!2026")
            with doc_path.open("rb") as f:
                up = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[("files", ("policy.md", f, "text/markdown"))],
                )
            doc_id = up.json()["documents"][0]["doc_id"]

            registry = app.state.services.tool_registry
            ctx = ToolContext(
                user=AuthenticatedUser(username="acme-admin", tenant_id="acme", role="admin")
            )
            summary_res = await registry.execute("summarize_document", {"doc_id": doc_id}, context=ctx)
            assert summary_res.success is True
            assert "Remote work allowed" in summary_res.output["summary"]


@pytest.mark.asyncio
async def test_rate_limit_enforced_on_chat_endpoint(test_settings):
    test_settings.rate_limit_requests = 2
    test_settings.rate_limit_window_seconds = 60
    app = create_app(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=InMemoryVectorStore(),
        llm_provider=FakeLLMProvider(),
    )

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await login_as(client, "acme-employee", "AcmeEmployee!2026")
            r1 = await client.post("/chat", headers=headers, json={"question": "Hello?"})
            r2 = await client.post("/chat", headers=headers, json={"question": "Hello again?"})
            r3 = await client.post("/chat", headers=headers, json={"question": "Blocked?"})
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
            assert r3.json()["error"] == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_chroma_vectorstore_real_persistence_and_deletion(test_settings, tmp_path: Path):
    import docx

    from app.services.vectorstore import ChromaVectorStore

    docx_path = tmp_path / "specs.docx"
    document = docx.Document()
    document.add_heading("Deployment Specs", level=1)
    document.add_paragraph("DocMind runs on FastAPI and stores embeddings persistently in ChromaDB.")
    document.save(str(docx_path))

    store = ChromaVectorStore(
        persist_dir=test_settings.chroma_persist_dir,
        collection_name="test_chroma_integration",
    )
    app = create_app(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=store,
        llm_provider=FakeLLMProvider(generate_responses=["DocMind stores embeddings in ChromaDB [specs.docx, p. 1]."]),
    )

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            headers = await login_as(client, "acme-admin", "AcmeAdmin!2026")
            with docx_path.open("rb") as f:
                up = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[
                        (
                            "files",
                            (
                                "specs.docx",
                                f,
                                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            ),
                        )
                    ],
                )
            assert up.status_code == 200
            doc_id = up.json()["documents"][0]["doc_id"]

            chat = await client.post(
                "/chat",
                headers=headers,
                json={"question": "Where does DocMind store embeddings?", "doc_ids": [doc_id]},
            )
            assert chat.status_code == 200
            assert len(chat.json()["sources"]) == 1
            assert chat.json()["sources"][0]["filename"] == "specs.docx"

            del_res = await client.delete(f"/documents/{doc_id}", headers=headers)
            assert del_res.status_code == 200
            assert del_res.json()["chunks_removed"] >= 1
            assert store.get_by_doc_id(doc_id, tenant_id="acme", role="admin") == []
