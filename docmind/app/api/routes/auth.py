"""Authentication endpoints: login, current user profile, and logout."""

from fastapi import APIRouter, Depends

from app.api.deps import ServiceContainer, get_current_user, get_services, _bearer_scheme
from app.core.exceptions import UnauthorizedError
from app.schemas.auth import (
    AuthenticatedUser,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse, summary="Authenticate and obtain a JWT token")
async def login(
    payload: LoginRequest,
    services: ServiceContainer = Depends(get_services),
) -> LoginResponse:
    """Verify credentials and return a signed JWT containing tenant_id and role claims."""
    try:
        user = services.auth_service.authenticate(payload.username, payload.password)
    except UnauthorizedError:
        services.audit_service.record(
            event_type="auth_denied",
            username=payload.username.strip() or "unknown",
            tenant_id="unknown",
            role="unknown",
            query="POST /auth/login",
            status="denied",
        )
        raise

    token, expires_in = services.auth_service.create_access_token(user)
    services.audit_service.record(
        event_type="auth_login",
        username=user.username,
        tenant_id=user.tenant_id,
        role=user.role,
        query="POST /auth/login",
        status="success",
    )
    return LoginResponse(access_token=token, expires_in=expires_in, user=user)


@router.get("/me", response_model=AuthenticatedUser, summary="Return the current authenticated user")
async def me(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
    """Return username, tenant_id, and role from the verified JWT token."""
    return user


@router.post("/logout", response_model=LogoutResponse, summary="Revoke the active JWT token")
async def logout(
    credentials=Depends(_bearer_scheme),
    services: ServiceContainer = Depends(get_services),
) -> LogoutResponse:
    """Revoke the current JWT token's JTI and log the logout event."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Missing or invalid Authorization header.")
    user = services.auth_service.revoke_token(credentials.credentials)
    services.audit_service.record(
        event_type="auth_logout",
        username=user.username,
        tenant_id=user.tenant_id,
        role=user.role,
        query="POST /auth/logout",
        status="success",
    )
    return LogoutResponse(logged_out=True)
