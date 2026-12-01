"""FastAPI application: REST API + the bundled web app.

Run it with ``disease-prediction serve`` or
``uvicorn --factory disease_prediction.api.app:create_app``.

Endpoints are generated from whatever trained models exist at start-up, so a
newly registered and trained disease appears without touching this file.
"""

# NOTE: no ``from __future__ import annotations`` here — FastAPI must see the real
# (dynamically generated) request-model classes on the endpoint signatures.

import logging
import time
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from disease_prediction import DISCLAIMER, __version__, config
from disease_prediction.api.schemas import (
    BatchResponse,
    DiseaseSummary,
    HealthResponse,
    PredictionResponse,
    build_batch_model,
    build_input_model,
)
from disease_prediction.inference import DiseaseModel, ModelStore, ValidationError

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

DESCRIPTION = f"""
Predict the risk of **heart disease**, **diabetes** and **breast cancer** from structured
patient data, with a per-prediction explanation of which inputs drove the result.

* `GET /api/v1/diseases` — available models and their test-set performance
* `GET /api/v1/diseases/{{id}}` — input schema (units, ranges, options) for building forms
* `POST /api/v1/diseases/{{id}}/predict` — one patient
* `POST /api/v1/diseases/{{id}}/predict/batch` — up to 1,000 patients

> ⚠️ {DISCLAIMER}
"""


def _register_prediction_routes(router: APIRouter, model: DiseaseModel) -> None:
    InputModel = build_input_model(model)
    BatchModel = build_batch_model(model, InputModel)
    tag = model.name

    def predict(
        payload: InputModel,  # type: ignore[valid-type]
        explain: bool = Query(True, description="Include the top contributing factors."),
        top_k: int = Query(5, ge=1, le=50, description="Number of factors to return."),
    ) -> PredictionResponse:
        try:
            result = model.predict_one(payload.model_dump(), explain=explain, top_k=top_k)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from None
        return PredictionResponse(**result, disclaimer=DISCLAIMER)

    def predict_batch(
        payload: BatchModel,  # type: ignore[valid-type]
        explain: bool = Query(False, description="Include factors for every record."),
        top_k: int = Query(5, ge=1, le=50),
    ) -> BatchResponse:
        records = [r.model_dump() for r in payload.records]
        try:
            results = model.predict(records, explain=explain, top_k=top_k)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from None
        return BatchResponse(
            disease=model.id,
            count=len(results),
            predictions=[PredictionResponse(**r) for r in results],
            disclaimer=DISCLAIMER,
        )

    router.add_api_route(
        f"/diseases/{model.id}/predict",
        predict,
        methods=["POST"],
        response_model=PredictionResponse,
        tags=[tag],
        summary=f"Predict {model.name.lower()} risk for one patient",
        operation_id=f"predict_{model.id}",
    )
    router.add_api_route(
        f"/diseases/{model.id}/predict/batch",
        predict_batch,
        methods=["POST"],
        response_model=BatchResponse,
        tags=[tag],
        summary=f"Predict {model.name.lower()} risk for many patients",
        operation_id=f"predict_batch_{model.id}",
    )


def create_app(models_dir: Path | None = None) -> FastAPI:
    config.setup_logging()
    store = ModelStore(models_dir)

    app = FastAPI(
        title="Disease Risk Prediction API",
        version=__version__,
        description=DESCRIPTION,
        license_info={"name": "MIT"},
    )
    app.state.store = store
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            # Revalidate the web app on every load (cheap 304s) so a redeploy is
            # never hidden behind a stale cached script.
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(ValidationError)
    async def validation_error_handler(_: Request, exc: ValidationError):
        return JSONResponse(status_code=422, content={"detail": exc.errors})

    router = APIRouter(prefix="/api/v1")

    @router.get(
        "/diseases",
        response_model=list[DiseaseSummary],
        tags=["Diseases"],
        summary="List available disease models",
    )
    def list_diseases():
        return [m.summary() for m in store]

    @router.get("/diseases/{disease_id}", tags=["Diseases"], summary="Input schema for a disease")
    def disease_schema(disease_id: str) -> dict:
        try:
            return store.get(disease_id).schema()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from None

    for model in store:
        _register_prediction_routes(router, model)
    app.include_router(router)

    @app.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health():
        ok = len(store) > 0 and not store.errors
        return {
            "status": "ok" if ok else "degraded",
            "version": __version__,
            "models_loaded": store.ids,
            "models_failed": store.errors,
        }

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    return app
