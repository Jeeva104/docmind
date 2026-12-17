"""Document management endpoints: upload, list, and delete."""

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.api.deps import ServiceContainer, get_services
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentListResponse,
    UploadResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and index one or more documents",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="PDF, DOCX, TXT, or MD files (max 20 MB each)."),
    services: ServiceContainer = Depends(get_services),
) -> UploadResponse:
    """Validate, deduplicate, chunk, embed, and index uploaded documents."""
    results = await services.ingestion_service.ingest_files(files)
    return UploadResponse(documents=results)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
async def list_documents(services: ServiceContainer = Depends(get_services)) -> DocumentListResponse:
    """Return metadata for all currently indexed documents."""
    docs = await services.ingestion_service.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.delete(
    "/{doc_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and its vector chunks",
)
async def delete_document(
    doc_id: str,
    services: ServiceContainer = Depends(get_services),
) -> DeleteDocumentResponse:
    """Remove the stored file, registry metadata, and vector embeddings for doc_id."""
    return await services.ingestion_service.delete_document(doc_id)
