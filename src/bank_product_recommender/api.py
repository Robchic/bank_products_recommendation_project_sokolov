from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from .config import DEFAULT_MODEL_PATH
from .inference import BankProductRecommender
from .schemas import HealthResponse, PredictRequest

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

METRICS_REGISTRY = CollectorRegistry()
REQUESTS_TOTAL = Counter("bank_recommender_requests_total", "Total API requests", ["endpoint", "status"], registry=METRICS_REGISTRY)
PREDICTIONS_TOTAL = Counter("bank_recommender_predictions_total", "Total predicted client snapshots", registry=METRICS_REGISTRY)
PREDICTION_LATENCY = Histogram("bank_recommender_prediction_latency_seconds", "Prediction latency in seconds", registry=METRICS_REGISTRY)
TOP_PRODUCT_TOTAL = Counter("bank_recommender_top_product_total", "Top-1 recommended products", ["product"], registry=METRICS_REGISTRY)
ERRORS_TOTAL = Counter("bank_recommender_errors_total", "API errors", ["endpoint"], registry=METRICS_REGISTRY)

app = FastAPI(
    title="Bank Product Recommendation API",
    description="Ranks bank products for customer snapshots",
    version="1.0.0",
)

recommender = BankProductRecommender.load(MODEL_PATH)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    REQUESTS_TOTAL.labels(endpoint="/health", status="ok").inc()
    return HealthResponse(status="ok", model_version=recommender.model_version)


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    start = time.perf_counter()
    try:
        result = recommender.predict(request.clients, top_k=request.top_k)
        PREDICTIONS_TOTAL.inc(len(request.clients))
        for item in result:
            recommendations = item.get("recommendations", [])
            if recommendations:
                TOP_PRODUCT_TOTAL.labels(product=recommendations[0]["product"]).inc()
        REQUESTS_TOTAL.labels(endpoint="/predict", status="ok").inc()
        return {"items": result}
    except Exception as exc:
        ERRORS_TOTAL.labels(endpoint="/predict").inc()
        REQUESTS_TOTAL.labels(endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(METRICS_REGISTRY), media_type=CONTENT_TYPE_LATEST)
