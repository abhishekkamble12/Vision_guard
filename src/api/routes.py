"""FastAPI route definitions for VisionGuard anomaly detection."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from src.anomaly.scoring import AnomalyScorer
from src.api.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    ModelsResponse,
    PredictionResponse,
    ServiceMetricsResponse,
)
from src.api.service import InferenceService, ResourceNotReadyError
from src.data.preprocessing import ImageValidationError
from src.db.models import InspectionRecord

router = APIRouter()


def get_service(request: Request) -> InferenceService:
    return request.app.state.service


def _record_to_schema(rec: InspectionRecord) -> PredictionResponse:
    return PredictionResponse(
        inspection_id=rec.inspection_id,
        filename=rec.filename,
        category=rec.category,
        model=rec.model,
        backend=rec.backend,
        prediction=rec.prediction,
        anomaly_score=rec.anomaly_score,
        threshold=rec.threshold,
        processing_time_ms=rec.processing_time_ms,
        heatmap_url=rec.heatmap_url,
        overlay_url=rec.overlay_url,
        mask_url=rec.mask_url,
        original_url=rec.original_url,
        created_at=rec.created_at,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(service: InferenceService = Depends(get_service)) -> HealthResponse:
    banks = service.available_memory_banks()
    db_kind = "postgresql" if "postgresql" in service.db.database_url else "sqlite"
    return HealthResponse(
        status="ok",
        device=str(service.device),
        loaded_models=service.loaded_models(),
        available_memory_banks=banks,
        database_url_kind=db_kind,
    )


@router.get("/models", response_model=ModelsResponse, tags=["models"])
def list_models(service: InferenceService = Depends(get_service)) -> ModelsResponse:
    banks = service.available_memory_banks()
    return ModelsResponse(
        models=service.get_model_catalog(banks),
        supported_categories=service.supported_categories(),
        supported_backends=service.supported_backends(),
    )


@router.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    file: UploadFile = File(...),
    category: str = Form("bottle"),
    model: str = Form("resnet18"),
    backend: str = Form("faiss_flat"),
    service: InferenceService = Depends(get_service),
) -> PredictionResponse:
    if backend.lower() not in AnomalyScorer.SUPPORTED_BACKENDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported backend '{backend}'. Choose from {AnomalyScorer.SUPPORTED_BACKENDS}",
        )
    payload = await file.read()
    try:
        rec = service.inspect_image(
            image_bytes=payload,
            filename=file.filename or "upload.png",
            category=category,
            model_name=model,
            backend=backend,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ResourceNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return _record_to_schema(rec)


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
async def predict_batch(
    files: list[UploadFile] = File(...),
    category: str = Form("bottle"),
    model: str = Form("resnet18"),
    backend: str = Form("faiss_flat"),
    service: InferenceService = Depends(get_service),
) -> BatchPredictionResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one image file is required for batch prediction.",
        )
    results: list[PredictionResponse] = []
    for f in files:
        payload = await f.read()
        try:
            rec = service.inspect_image(
                image_bytes=payload,
                filename=f.filename or "upload.png",
                category=category,
                model_name=model,
                backend=backend,
            )
        except ImageValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ResourceNotReadyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        results.append(_record_to_schema(rec))

    return BatchPredictionResponse(count=len(results), results=results)


@router.get("/inspections", response_model=list[PredictionResponse], tags=["inspections"])
def list_inspections(
    limit: int = 100,
    service: InferenceService = Depends(get_service),
) -> list[PredictionResponse]:
    rows = service.db.list_inspections(limit=min(max(limit, 1), 500))
    return [_record_to_schema(r) for r in rows]


@router.get("/inspections/{inspection_id}", response_model=PredictionResponse, tags=["inspections"])
def get_inspection(
    inspection_id: str,
    service: InferenceService = Depends(get_service),
) -> PredictionResponse:
    rec = service.db.get_inspection(inspection_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection '{inspection_id}' not found.",
        )
    return _record_to_schema(rec)


@router.get("/metrics", response_model=ServiceMetricsResponse, tags=["metrics"])
def get_metrics(service: InferenceService = Depends(get_service)) -> ServiceMetricsResponse:
    summary = service.db.get_metrics_summary()
    return ServiceMetricsResponse(**summary)


@router.get("/artifacts/{filename}", tags=["artifacts"])
def get_artifact(filename: str, service: InferenceService = Depends(get_service)) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    target = (service.heatmaps_dir / safe_name).resolve()
    if not str(target).startswith(str(service.heatmaps_dir.resolve())) or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found.")
    return FileResponse(target, media_type="image/png")
