"""
API routes.

This file contains all endpoint definitions.
"""

from fastapi import APIRouter, HTTPException

from config import FEATURE_NAMES, MODEL_NAME, MODEL_ALIAS
from schemas import PredictionRequest, PredictionResponse, BatchPredictionRequest
from model_service import ModelService
from prediction_logger import log_prediction
import pandas as pd
from config import LOG_FILE

router = APIRouter()
model_service = ModelService()


@router.get("/")
def home():
    """
    Home endpoint to confirm API is running.
    """

    return {
        "message": "Breast Cancer ML Model Serving API is running"
    }


@router.get("/health")
def health_check():
    """
    Health check endpoint.

    Used by Docker, Kubernetes, or load balancers to check service health.
    """

    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS
    }


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Single prediction endpoint.

    Steps:
    ------
    1. Validate number of features.
    2. Run model prediction.
    3. Log prediction.
    4. Return prediction response.
    """

    if len(request.features) != len(FEATURE_NAMES):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(FEATURE_NAMES)} features, got {len(request.features)}"
        )

    response = model_service.predict(request.features)

    log_prediction(response)

    return response

@router.post("/predict_batch")
def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction endpoint.

    Used when we want predictions for multiple records in one API call.
    """

    for row in request.features:
        if len(row) != len(FEATURE_NAMES):
            raise HTTPException(
                status_code=400,
                detail=f"Each row must contain {len(FEATURE_NAMES)} features"
            )

    responses = model_service.predict_batch(request.features)

    for response in responses:
        log_prediction(response)

    return {
        "total_predictions": len(responses),
        "results": responses
    }

@router.get("/metrics-summary")
def metrics_summary():
    """
    Return simple monitoring metrics from prediction logs.

    This endpoint simulates a lightweight monitoring dashboard.

    Metrics returned:
    -----------------
    1. Total prediction requests
    2. Average model latency
    3. P95 model latency
    4. P99 model latency
    5. Average confidence
    6. Fallback rate

    Returns
    -------
    dict
        Summary of prediction monitoring metrics.
    """

    logs_df = pd.read_csv(LOG_FILE)

    if logs_df.empty:
        return {
            "message": "No prediction logs available yet"
        }

    total_requests = len(logs_df)
    avg_latency = logs_df["latency_ms"].mean()
    p95_latency = logs_df["latency_ms"].quantile(0.95)
    p99_latency = logs_df["latency_ms"].quantile(0.99)
    avg_confidence = logs_df["confidence"].mean()

    fallback_rate = (
        logs_df["decision_source"].eq("fallback").mean() * 100
    )

    return {
        "total_requests": int(total_requests),
        "avg_latency_ms": round(float(avg_latency), 4),
        "p95_latency_ms": round(float(p95_latency), 4),
        "p99_latency_ms": round(float(p99_latency), 4),
        "avg_confidence": round(float(avg_confidence), 4),
        "fallback_rate_percent": round(float(fallback_rate), 2)
    }