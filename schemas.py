"""
Pydantic schemas for API request and response validation.
"""

from typing import List
from pydantic import BaseModel


class PredictionRequest(BaseModel):
    """
    Request schema for single prediction.

    features:
        List of 30 numeric feature values.
    """

    features: List[float]


class PredictionResponse(BaseModel):
    """
    Response schema returned by prediction endpoint.
    """

    timestamp: str
    model_name: str
    model_alias: str
    prediction: int
    confidence: float
    final_prediction: int
    decision_source: str
    latency_ms: float

class BatchPredictionRequest(BaseModel):
    """
    Request schema for batch prediction.

    features:
        List of rows, where each row contains 30 numeric feature values.
    """

    features: List[List[float]]