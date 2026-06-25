FROM python:3.10-slim

WORKDIR /app

ENV MODEL_URI=/app/mlruns/1/models/m-725c307b809b4d5c8aed255bb1989fd1/artifacts

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
