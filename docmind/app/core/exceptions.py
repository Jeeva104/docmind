"""Domain exceptions and consistent API error schema."""

from typing import Any

from fastapi import HTTPException, status


class DocMindError(Exception):
    """Base exception for DocMind domain errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ValidationError(DocMindError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "validation_error"


class PayloadTooLargeError(DocMindError):
    status_code = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)
    code = "payload_too_large"


class UnsupportedMediaTypeError(DocMindError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_media_type"


class DocumentNotFoundError(DocMindError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "document_not_found"


class UnauthorizedError(DocMindError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"


class ForbiddenError(DocMindError):
    status_code = status.HTTP_403_FORBIDDEN
    code = "forbidden"


class RateLimitExceededError(DocMindError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "rate_limit_exceeded"


class ExternalServiceError(DocMindError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "external_service_error"


def to_http_exception(exc: DocMindError) -> HTTPException:
    """Convert a domain exception into an HTTPException."""
    return HTTPException(status_code=exc.status_code, detail=exc.message)
