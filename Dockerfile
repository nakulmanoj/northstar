FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifests
COPY pyproject.toml .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[all]" streamlit

# Copy source code and application files
COPY src/ ./src/
COPY app/ ./app/
COPY samples/ ./samples/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY .env.example ./.env

# Install package in editable mode
RUN pip install --no-cache-dir -e .

EXPOSE 8000 8501

CMD ["uvicorn", "northstar.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
