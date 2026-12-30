"""Document management endpoints: upload, list, and delete with tenant/role enforcement."""

from fastapi import APIRouter, Depends, File, Form, UploadFile, status

from app.api.deps import ServiceContainer, get_current_user, get_services, require_roles
from app.schemas.auth import AuthenticatedUser
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentListResponse,
    UploadResponse,
)
from app.services.ingestion import parse_allowed_roles

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and index one or more documents (admin/manager only)",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="PDF, DOCX, TXT, or MD files (max 20 MB each)."),
    allowed_roles: str | None = Form(
        default=None,
        description="Optional comma-separated roles within your tenant: admin,manager,employee.",
    ),
    user: AuthenticatedUser = Depends(require_roles("admin", "manager")),
    services: ServiceContainer = Depends(get_services),
) -> UploadResponse:
    """Validate, deduplicate within tenant, tag with tenant/roles, chunk, embed, and index."""
    parsed_roles = parse_allowed_roles(allowed_roles)
    results = await services.ingestion_service.ingest_files(
        files,
        user=user,
        allowed_roles=parsed_roles,
    )
    return UploadResponse(documents=results)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed documents accessible to the authenticated user",
)
async def list_documents(
    user: AuthenticatedUser = Depends(get_current_user),
    services: ServiceContainer = Depends(get_services),
) -> DocumentListResponse:
    """Return metadata for documents matching the caller's verified tenant_id and role."""
    docs = await services.ingestion_service.list_documents(user=user)
    return DocumentListResponse(documents=docs, total=len(docs))


@router.delete(
    "/{doc_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and its vector chunks (admin/manager within tenant)",
)
async def delete_document(
    doc_id: str,
    user: AuthenticatedUser = Depends(require_roles("admin", "manager")),
    services: ServiceContainer = Depends(get_services),
) -> DeleteDocumentResponse:
    """Remove stored file, registry metadata, and vector embeddings within caller's tenant."""
    return await services.ingestion_service.delete_document(doc_id, user=user)
