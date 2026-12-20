from enum import StrEnum

from pydantic import BaseModel


class ComponentStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"


class ServiceStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"


class Health(BaseModel):
    status: ServiceStatus
    postgres: ComponentStatus
    qdrant: ComponentStatus
