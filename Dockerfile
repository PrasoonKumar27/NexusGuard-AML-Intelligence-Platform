FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the image compact
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and configuration
COPY setup.py README.md LICENSE ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY notebooks/ ./notebooks/
COPY tests/ ./tests/

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8000 8501

# Default command serves the FastAPI backend
CMD ["uvicorn", "nexusguard.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
