"""
FastAPI application entry point.

Run:
----
uvicorn app:app --reload
"""

import time

from fastapi import FastAPI, Request

from routes import router
from prediction_logger import initialize_log_file


initialize_log_file()

app = FastAPI(
    title="Breast Cancer ML Model Serving API",
    description="Production-style FastAPI app for MLflow champion model serving",
    version="2.0.0"
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """
    Middleware to measure total API request processing time.

    This includes:
    1. Request validation
    2. Route execution
    3. Model prediction
    4. Response creation

    The result is added to response headers as:
    X-Process-Time
    """

    start_time = time.time()

    response = await call_next(request)

    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)

    return response


app.include_router(router)