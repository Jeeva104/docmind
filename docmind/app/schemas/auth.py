"""Schemas for authentication, users, roles, and JWT tokens."""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["admin", "manager", "employee"]
VALID_ROLES: tuple[Role, ...] = ("admin", "manager", "employee")
UPLOAD_DELETE_ROLES: frozenset[str] = frozenset({"admin", "manager"})


class AuthenticatedUser(BaseModel):
    """Verified identity extracted strictly from a validated JWT token."""

    username: str
    tenant_id: str
    role: Role


class LoginRequest(BaseModel):
    """Credentials payload for POST /auth/login."""

    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    """JWT access token response returned on successful login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: AuthenticatedUser


class LogoutResponse(BaseModel):
    """Response returned from POST /auth/logout."""

    logged_out: bool = True
