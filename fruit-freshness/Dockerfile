# Lightweight CPU image for serving the fruit-ripeness classifier via FastAPI.
FROM python:3.11-slim

WORKDIR /app

# System deps needed by Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Install only what's needed to run the API (CPU-only torch is NOT required
# at inference time since we serve the ONNX model, keeping the image small).
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
