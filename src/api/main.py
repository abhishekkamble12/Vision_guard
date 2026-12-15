"""FastAPI application entrypoint and lifespan configuration."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.api.service import InferenceService
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def create_app(service: InferenceService | None = None) -> FastAPI:
    """Create and configure the VisionGuard FastAPI application."""
    setup_logging()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app_instance.state, "service") or app_instance.state.service is None:
            preload = os.getenv("PRELOAD_MODELS", "false").lower() == "true"
            app_instance.state.service = InferenceService(preload_models=preload)
            logger.info("VisionGuard FastAPI service initialized (preload=%s).", preload)
        yield
        logger.info("VisionGuard FastAPI service shutting down.")

    application = FastAPI(
        title="VisionGuard Anomaly Detection API",
        description="Unsupervised industrial visual anomaly detection and defect localization.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if service is not None:
        application.state.service = service

    application.include_router(router)
    return application


app = create_app()
