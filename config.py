"""
Configuration file for FastAPI model serving app.

This file stores constants used across the project.
Keeping configuration separate makes the project easier to maintain.
"""

import os

MODEL_NAME = "BreastCancerBestModel"
MODEL_ALIAS = "champion"
CONFIDENCE_THRESHOLD = 0.80

MODEL_URI = os.getenv("MODEL_URI", f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

LOG_FILE = "logs/api_prediction_logs.csv"

FEATURE_NAMES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error",
    "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area",
    "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension"
]
