"""Tenant-admin audit log inspection endpoint."""

from fastapi import APIRouter, Depends, Query

from app.api.deps import ServiceContainer, get_services, require_roles
from app.schemas.audit import AuditEventType, AuditLogResponse
from app.schemas.auth import AuthenticatedUser

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get(
    "/logs",
    response_model=AuditLogResponse,
    summary="Read audit logs for the authenticated admin's tenant",
)
async def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    event_type: AuditEventType | None = Query(default=None),
    user: AuthenticatedUser = Depends(require_roles("admin")),
    services: ServiceContainer = Depends(get_services),
) -> AuditLogResponse:
    """Return audit entries strictly scoped to the verified admin's tenant_id."""
    entries = services.audit_service.list_for_tenant(
        tenant_id=user.tenant_id,
        limit=limit,
        event_type=event_type,
    )
    return AuditLogResponse(tenant_id=user.tenant_id, entries=entries, total=len(entries))
