"""
Prediction logging utility.

This module saves prediction results into a CSV file.
In production, this could be replaced by a database, Kafka, ELK, or cloud logging.
"""

import os
import pandas as pd

from config import LOG_FILE


def initialize_log_file() -> None:
    """
    Create prediction log file if it does not exist.
    """

    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    if not os.path.exists(LOG_FILE):
        pd.DataFrame(columns=[
            "timestamp",
            "model_name",
            "model_alias",
            "prediction",
            "confidence",
            "final_prediction",
            "decision_source",
            "latency_ms"
        ]).to_csv(LOG_FILE, index=False)


def log_prediction(response: dict) -> None:
    """
    Append one prediction response to CSV log file.

    Parameters
    ----------
    response : dict
        Prediction response returned by model service.
    """

    log_df = pd.DataFrame([response])

    log_df.to_csv(
        LOG_FILE,
        mode="a",
        header=False,
        index=False
    )