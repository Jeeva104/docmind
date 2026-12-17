"""Health check endpoint."""

from fastapi import APIRouter, Depends

from app.api.deps import ServiceContainer, get_services
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(services: ServiceContainer = Depends(get_services)) -> HealthResponse:
    """Return service status, active model names, and indexed document count."""
    docs = await services.ingestion_service.list_documents()
    return HealthResponse(
        status="ok",
        app=services.settings.app_name,
        version=services.settings.app_version,
        environment=services.settings.environment,
        llm_model=services.settings.gemini_model,
        embedding_model=services.settings.embedding_model,
        documents_indexed=len(docs),
    )
