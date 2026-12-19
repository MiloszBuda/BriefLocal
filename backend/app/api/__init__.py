"""FastAPI REST and SSE endpoints plus async background job manager."""

from .jobs import JobManager
from .routes import router

__all__ = ["JobManager", "router"]
