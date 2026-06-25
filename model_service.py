"""
Model service module.

Responsibilities:
-----------------
1. Load champion model from MLflow Model Registry.
2. Convert API input into model-ready DataFrame.
3. Run prediction.
4. Calculate confidence.
5. Apply fallback logic.
6. Return structured prediction response.
"""

import time
from datetime import datetime
from typing import List

import mlflow.sklearn
import numpy as np
import pandas as pd

from config import (
    MODEL_NAME,
    MODEL_ALIAS,
    MODEL_URI,
    CONFIDENCE_THRESHOLD,
    FEATURE_NAMES
)


class ModelService:
    """
    Service class for model loading and inference.
    """

    def __init__(self):
        """
        Load MLflow champion model once when service starts.
        """

        self.model = mlflow.sklearn.load_model(MODEL_URI)

    def predict(self, features: List[float]) -> dict:
        """
        Make prediction for one input row.

        Parameters
        ----------
        features : List[float]
            List of 30 feature values.

        Returns
        -------
        dict
            Prediction result with confidence, fallback decision, and latency.
        """

        start_time = time.time()

        input_df = pd.DataFrame([features], columns=FEATURE_NAMES)

        prediction = self.model.predict(input_df)[0]
        probabilities = self.model.predict_proba(input_df)[0]

        confidence = float(np.max(probabilities))

        if confidence >= CONFIDENCE_THRESHOLD:
            final_prediction = int(prediction)
            decision_source = "model"
        else:
            final_prediction = -1
            decision_source = "fallback"

        latency_ms = (time.time() - start_time) * 1000

        return {
            "timestamp": datetime.now().isoformat(),
            "model_name": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "prediction": int(prediction),
            "confidence": confidence,
            "final_prediction": final_prediction,
            "decision_source": decision_source,
            "latency_ms": latency_ms
        }
    
    def predict_batch(self, batch_features: List[List[float]]) -> list:
        """
        Make predictions for multiple input rows.

        Parameters
        ----------
        batch_features : List[List[float]]
            Multiple rows of input features.

        Returns
        -------
        list
            List of prediction responses.
        """

        results = []

        for features in batch_features:
            result = self.predict(features)
            results.append(result)

        return results