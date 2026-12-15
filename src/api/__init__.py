"""FastAPI inference service package."""

from src.api.main import app, create_app
from src.api.service import InferenceService

__all__ = ["app", "create_app", "InferenceService"]
