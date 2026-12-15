"""Pydantic schemas for VisionGuard FastAPI inference endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str
    loaded_models: list[str]
    available_memory_banks: dict[str, list[str]]
    database_url_kind: str


class ModelInfo(BaseModel):
    name: str
    display_name: str
    embed_dim: int
    input_size: tuple[int, int]
    grid_size: tuple[int, int]
    available_categories: list[str]


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    supported_categories: list[str]
    supported_backends: list[str]


class PredictionResponse(BaseModel):
    inspection_id: str
    filename: str
    category: str
    model: str
    backend: str
    prediction: str = Field(description="'normal' or 'anomaly'")
    anomaly_score: float
    threshold: float
    processing_time_ms: float
    heatmap_url: str
    overlay_url: str
    mask_url: str
    original_url: str
    created_at: datetime


class BatchPredictionResponse(BaseModel):
    count: int
    results: list[PredictionResponse]


class ModelAggregateMetrics(BaseModel):
    count: int
    avg_processing_time_ms: float
    avg_anomaly_score: float


class ServiceMetricsResponse(BaseModel):
    total_inspections: int
    anomalies_detected: int
    normal_products: int
    avg_processing_time_ms: float
    by_model: dict[str, ModelAggregateMetrics]
