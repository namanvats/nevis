"""OpenAPI descriptions of the error responses, which all share one body."""

from http import HTTPStatus
from typing import Any

from app.schemas.error import ErrorResponse


def error_responses(*statuses: HTTPStatus) -> dict[int | str, dict[str, Any]]:
    return {
        status.value: {"model": ErrorResponse, "description": status.phrase}
        for status in (HTTPStatus.UNAUTHORIZED, *statuses, HTTPStatus.UNPROCESSABLE_ENTITY)
    }
