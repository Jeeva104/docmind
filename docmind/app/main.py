"""FastAPI application factory, lifespan management, middleware, and router mounting."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.deps import ServiceContainer
from app.api.routes import audit, auth, chat, documents, health
from app.core.config import Settings, get_settings
from app.core.exceptions import DocMindError
from app.core.logging import request_id_ctx, setup_logging
from app.core.rate_limit import InMemoryRateLimiter
from app.schemas.common import ErrorResponse
from app.services.agent import AgentService
from app.services.audit import AuditService
from app.services.auth import AuthService
from app.services.document_registry import DocumentRegistry
from app.services.embeddings import EmbeddingProvider, SentenceTransformerEmbeddingProvider
from app.services.ingestion import IngestionService
from app.services.llm import GeminiLLMProvider, LLMProvider
from app.services.memory import InMemorySessionStore, SessionMemory
from app.services.rag import RAGService
from app.services.tools.calculator import CalculatorTool
from app.services.tools.datetime_tool import DateTimeTool
from app.services.tools.list_documents import ListDocumentsTool
from app.services.tools.registry import ToolRegistry
from app.services.tools.search_documents import SearchDocumentsTool
from app.services.tools.summarize_document import SummarizeDocumentTool
from app.services.vectorstore import ChromaVectorStore, VectorStore

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _build_tool_registry(
    settings: Settings,
    rag_service: RAGService,
    vector_store: VectorStore,
    registry: DocumentRegistry,
    llm_provider: LLMProvider,
) -> ToolRegistry:
    tool_registry = ToolRegistry(default_timeout_seconds=settings.tool_timeout_seconds)
    tool_registry.register(SearchDocumentsTool(rag_service=rag_service))
    tool_registry.register(
        SummarizeDocumentTool(
            vector_store=vector_store,
            registry=registry,
            llm_provider=llm_provider,
            prompts_dir=settings.prompts_dir,
        )
    )
    tool_registry.register(CalculatorTool())
    tool_registry.register(DateTimeTool())
    tool_registry.register(ListDocumentsTool(registry=registry))
    return tool_registry


def create_app(
    settings: Settings | None = None,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: VectorStore | None = None,
    llm_provider: LLMProvider | None = None,
    memory: SessionMemory | None = None,
) -> FastAPI:
    """Create and configure a FastAPI DocMind application instance."""
    active_settings = settings or get_settings()
    setup_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_settings.ensure_directories()

        emb = embedding_provider or SentenceTransformerEmbeddingProvider(
            model_name=active_settings.embedding_model,
            batch_size=active_settings.embedding_batch_size,
        )
        store = vector_store or ChromaVectorStore(
            persist_dir=active_settings.chroma_persist_dir,
            collection_name=active_settings.chroma_collection_name,
        )
        llm = llm_provider or GeminiLLMProvider(
            api_key=active_settings.gemini_api_key,
            model=active_settings.gemini_model,
            default_temperature=active_settings.gemini_temperature,
        )
        session_memory = memory or InMemorySessionStore(
            max_turns=active_settings.memory_max_turns
        )
        data_root = active_settings.upload_dir.parent
        doc_registry = DocumentRegistry(registry_path=data_root / "documents.json")
        auth_service = AuthService(settings=active_settings)
        audit_service = AuditService(log_path=data_root / "audit_log.jsonl")
        ingestion = IngestionService(
            settings=active_settings,
            embedding_provider=emb,
            vector_store=store,
            registry=doc_registry,
            audit_service=audit_service,
        )
        rag = RAGService(
            settings=active_settings,
            embedding_provider=emb,
            vector_store=store,
            llm_provider=llm,
            memory=session_memory,
            audit_service=audit_service,
        )
        tools = _build_tool_registry(
            settings=active_settings,
            rag_service=rag,
            vector_store=store,
            registry=doc_registry,
            llm_provider=llm,
        )
        agent = AgentService(
            settings=active_settings,
            llm_provider=llm,
            tool_registry=tools,
            memory=session_memory,
            audit_service=audit_service,
        )
        rate_limiter = InMemoryRateLimiter(
            max_requests=active_settings.rate_limit_requests,
            window_seconds=active_settings.rate_limit_window_seconds,
        )

        fastapi_app.state.services = ServiceContainer(
            settings=active_settings,
            embedding_provider=emb,
            vector_store=store,
            llm_provider=llm,
            memory=session_memory,
            auth_service=auth_service,
            audit_service=audit_service,
            ingestion_service=ingestion,
            rag_service=rag,
            tool_registry=tools,
            agent_service=agent,
            rate_limiter=rate_limiter,
        )
        logger.info("DocMind startup complete (model=%s)", active_settings.gemini_model)
        yield
        logger.info("DocMind shutdown complete")

    fastapi_app = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description="Permission-Aware Multi-Tenant RAG Document Q&A Chatbot with Tool-Calling Agent",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "HTTP request",
                extra={
                    "extra_data": {
                        "method": request.method,
                        "path": request.url.path,
                        "latency_ms": elapsed_ms,
                    }
                },
            )
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response

    @fastapi_app.exception_handler(DocMindError)
    async def docmind_error_handler(_request: Request, exc: DocMindError) -> JSONResponse:
        body = ErrorResponse(
            error=exc.code,
            message=exc.message,
            request_id=request_id_ctx.get(),
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            error="validation_error",
            message="Request validation failed.",
            request_id=request_id_ctx.get(),
            details={"errors": exc.errors()},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=body.model_dump(),
        )

    @fastapi_app.exception_handler(HTTPException)
    async def http_error_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        body = ErrorResponse(
            error="http_error",
            message=str(exc.detail),
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @fastapi_app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        body = ErrorResponse(
            error="internal_error",
            message="An unexpected internal error occurred.",
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
        )

    fastapi_app.include_router(health.router)
    fastapi_app.include_router(auth.router)
    fastapi_app.include_router(documents.router)
    fastapi_app.include_router(chat.router)
    fastapi_app.include_router(audit.router)

    if STATIC_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @fastapi_app.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return fastapi_app


app = create_app()
