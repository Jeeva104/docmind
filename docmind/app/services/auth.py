"""Authentication, bcrypt password hashing, JWT issuance/verification, and demo tenant users."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import threading
import uuid

import bcrypt
import jwt

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError
from app.schemas.auth import AuthenticatedUser, Role, VALID_ROLES


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Stored user identity with bcrypt-hashed password."""

    username: str
    tenant_id: str
    role: Role
    password_hash: bytes


def hash_password(password: str) -> bytes:
    """Hash a plaintext password using bcrypt with a fresh salt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())


def verify_password(password: str, password_hash: bytes) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash)
    except Exception:
        return False


@lru_cache(maxsize=1)
def build_demo_users() -> dict[str, UserRecord]:
    """Seed 2 demo tenants (acme, globex) with admin, manager, and employee roles."""
    seeds: list[tuple[str, str, Role, str]] = [
        ("acme-admin", "acme", "admin", "AcmeAdmin!2026"),
        ("acme-manager", "acme", "manager", "AcmeManager!2026"),
        ("acme-employee", "acme", "employee", "AcmeEmployee!2026"),
        ("globex-admin", "globex", "admin", "GlobexAdmin!2026"),
        ("globex-manager", "globex", "manager", "GlobexManager!2026"),
        ("globex-employee", "globex", "employee", "GlobexEmployee!2026"),
    ]
    return {
        username: UserRecord(
            username=username,
            tenant_id=tenant_id,
            role=role,
            password_hash=hash_password(password),
        )
        for username, tenant_id, role, password in seeds
    }


class AuthService:
    """Handles user credential verification and HS256 JWT token lifecycle."""

    _ALLOWED_ALGORITHMS = ["HS256"]

    def __init__(
        self,
        settings: Settings,
        users: dict[str, UserRecord] | None = None,
    ) -> None:
        if settings.jwt_algorithm not in self._ALLOWED_ALGORITHMS:
            raise ValueError(f"Unsupported JWT algorithm '{settings.jwt_algorithm}'. Only HS256 is allowed.")
        self._secret = settings.jwt_secret
        self._algorithm = settings.jwt_algorithm
        self._expire_minutes = settings.jwt_expire_minutes
        self._users = users if users is not None else build_demo_users()
        self._revoked_jtis: set[str] = set()
        self._lock = threading.Lock()

    def authenticate(self, username: str, password: str) -> AuthenticatedUser:
        """Validate username and password; raise UnauthorizedError on failure."""
        record = self._users.get(username.strip())
        if record is None or not verify_password(password, record.password_hash):
            raise UnauthorizedError("Invalid username or password.")
        return AuthenticatedUser(
            username=record.username,
            tenant_id=record.tenant_id,
            role=record.role,
        )

    def create_access_token(
        self,
        user: AuthenticatedUser,
        expires_delta: timedelta | None = None,
    ) -> tuple[str, int]:
        """Issue a signed JWT containing sub, tenant_id, role, iat, exp, and jti."""
        now = datetime.now(timezone.utc)
        delta = expires_delta if expires_delta is not None else timedelta(minutes=self._expire_minutes)
        exp = now + delta
        payload = {
            "sub": user.username,
            "tenant_id": user.tenant_id,
            "role": user.role,
            "jti": str(uuid.uuid4()),
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        token = jwt.encode(payload, self._secret, algorithm=self._algorithm)
        return token, max(0, int(delta.total_seconds()))

    def verify_token(self, token: str) -> AuthenticatedUser:
        """Decode and validate JWT signature, expiry, and tenant/role claims."""
        if not token or not token.strip():
            raise UnauthorizedError("Missing authentication token.")
        try:
            payload = jwt.decode(
                token,
                self._secret,
                algorithms=self._ALLOWED_ALGORITHMS,
                options={"require": ["sub", "tenant_id", "role", "exp", "jti"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise UnauthorizedError("Authentication token has expired.") from exc
        except jwt.PyJWTError as exc:
            raise UnauthorizedError("Invalid authentication token.") from exc

        jti = str(payload.get("jti", ""))
        with self._lock:
            if jti in self._revoked_jtis:
                raise UnauthorizedError("Authentication token has been revoked.")

        username = str(payload.get("sub", "")).strip()
        tenant_id = str(payload.get("tenant_id", "")).strip()
        role = payload.get("role")

        if not username or not tenant_id or role not in VALID_ROLES:
            raise UnauthorizedError("Authentication token has invalid claims.")

        return AuthenticatedUser(username=username, tenant_id=tenant_id, role=role)

    def revoke_token(self, token: str) -> AuthenticatedUser:
        """Validate and revoke a token's JTI on logout."""
        user = self.verify_token(token)
        payload = jwt.decode(
            token,
            self._secret,
            algorithms=self._ALLOWED_ALGORITHMS,
            options={"require": ["jti"]},
        )
        jti = str(payload["jti"])
        with self._lock:
            self._revoked_jtis.add(jti)
        return user
