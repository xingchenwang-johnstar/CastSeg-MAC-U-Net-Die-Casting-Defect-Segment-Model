# -*- coding: utf-8 -*-
"""Defect-detection FastAPI service.

Endpoints:
    GET  /            service and model information
    GET  /health      health check (including model load status)
    POST /predict     upload an image and receive the overall defect ratio,
                      per-region detection boxes with defect ratios and,
                      optionally, an overlay visualization (base64 PNG)

Run:
    uvicorn defect_api:app --host 0.0.0.0 --port 8000
or:
    python defect_api.py

Environment variables:
    DEFECT_MODEL_PATH    model weights path (default: torch_teacher_unet.pth next to this file)
    DEFECT_DEVICE        auto / cpu / cuda (default auto)
    DEFECT_INPUT_SIZE    model input side length (default 256)
    DEFECT_THRESHOLD     default segmentation threshold (default 0.5)
    DEFECT_MAX_UPLOAD_MB upload size limit (default 40)
    DEFECT_API_HOST      bind address (default 0.0.0.0)
    DEFECT_API_PORT      bind port (default 8000); change it if the port is taken
"""

import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from defect_pipeline import (
    DEFAULT_THRESHOLD,
    DefectPipeline,
    InvalidImageError,
    decode_image,
)

MAX_UPLOAD_BYTES = int(os.environ.get("DEFECT_MAX_UPLOAD_MB", "40")) * 1024 * 1024
API_VERSION = "2.0.0"

state: Dict[str, Optional[object]] = {"pipeline": None, "error": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load and warm up the model on startup, release it on shutdown."""
    try:
        pipeline = DefectPipeline(
            weights_path=os.environ.get("DEFECT_MODEL_PATH") or None,
            device=os.environ.get("DEFECT_DEVICE", "auto"),
            input_size=int(os.environ.get("DEFECT_INPUT_SIZE", "256")),
            threshold=float(os.environ.get("DEFECT_THRESHOLD", str(DEFAULT_THRESHOLD))),
        )
        pipeline.warmup()
        state["pipeline"] = pipeline
        state["error"] = None
    except Exception as error:  # noqa: BLE001
        state["pipeline"] = None
        state["error"] = f"{type(error).__name__}: {error}"

    yield

    state["pipeline"] = None


app = FastAPI(
    title="CastSeg Defect Inspection API",
    description=(
        "Internal defect detection for die-cast parts: image preprocessing + "
        "U-Net inference + detection-box post-processing"
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# --------------------------- data models ---------------------------
class ImageSize(BaseModel):
    width: int
    height: int


class BoxResult(BaseModel):
    index: int = Field(description="Detection box index (sorted by defect pixels, descending)")
    x: int
    y: int
    w: int
    h: int
    box_area: int
    defect_pixels: int
    defect_ratio: float = Field(description="Defect-pixel ratio inside the box (%)")
    component_count: int
    component_ids: List[int]


class PredictResponse(BaseModel):
    filename: str
    image_size: ImageSize
    image_pixels: int
    total_defect_pixels: int
    image_defect_ratio: float = Field(description="Defect-pixel ratio over the whole image (%)")
    component_count: int
    box_count: int
    min_box_side: int = Field(description="Minimum allowed box side (pixels)")
    threshold: float
    model_input_size: int
    device: str
    probability_max: float
    elapsed_seconds: float
    boxes: List[BoxResult]
    overlay_png_base64: Optional[str] = Field(
        default=None, description="PNG with the segmentation and boxes drawn over the source image (base64)"
    )


class HealthResponse(BaseModel):
    status: str
    api_version: str
    model_loaded: bool
    model: Optional[dict] = None
    error: Optional[str] = None


class ServiceInfo(BaseModel):
    name: str
    version: str
    endpoints: List[str]
    model_loaded: bool


# --------------------------- internal helpers ---------------------------
def get_pipeline() -> DefectPipeline:
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"model not ready: {state.get('error') or 'unknown reason'}",
        )
    return pipeline


# --------------------------- endpoints ---------------------------
@app.get("/", response_model=ServiceInfo, summary="Service information")
def root():
    return ServiceInfo(
        name="CastSeg Defect Inspection API",
        version=API_VERSION,
        endpoints=["GET /", "GET /health", "POST /predict"],
        model_loaded=state.get("pipeline") is not None,
    )


@app.get("/health", response_model=HealthResponse, summary="Health check")
def health():
    pipeline = state.get("pipeline")
    if pipeline is None:
        return HealthResponse(
            status="degraded",
            api_version=API_VERSION,
            model_loaded=False,
            error=state.get("error"),
        )
    return HealthResponse(
        status="ok",
        api_version=API_VERSION,
        model_loaded=True,
        model=pipeline.info(),
    )


@app.post("/predict", response_model=PredictResponse, summary="Defect detection")
def predict(
    file: UploadFile = File(..., description="Image to inspect (png/jpg/bmp/tif)"),
    threshold: Optional[float] = Query(
        default=None, ge=0.01, le=0.99, description="Segmentation threshold; defaults to the service setting"
    ),
    include_overlay: bool = Query(default=False, description="Whether to return the overlay visualization"),
):
    pipeline = get_pipeline()

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="uploaded content is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"image too large, limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    try:
        image: Image.Image = decode_image(data)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    try:
        payload = pipeline.analyze(
            image,
            threshold=threshold,
            include_overlay=include_overlay,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"inference failed: {error}") from error

    payload["filename"] = file.filename or "upload"
    return payload


@app.exception_handler(InvalidImageError)
def handle_invalid_image(_request, error):
    return JSONResponse(status_code=400, content={"detail": str(error)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("DEFECT_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("DEFECT_API_PORT", "8000")),
    )
