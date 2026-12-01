# Self-contained image: installs pinned dependencies, trains every model at
# build time (≈1 min) and serves the API + web app with uvicorn.
#
#   docker build -t disease-prediction .
#   docker run -p 8000:8000 disease-prediction   ->  http://localhost:8000

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DP_HOME=/app \
    DP_DATA_DIR=/app/data/raw \
    DP_MODELS_DIR=/app/models \
    DP_REPORTS_DIR=/app/reports \
    MPLCONFIGDIR=/tmp/matplotlib

# XGBoost needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

COPY data ./data
RUN disease-prediction train --all --no-plots

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# Scale out with more workers (CPU-bound inference) or more container replicas.
CMD ["uvicorn", "--factory", "disease_prediction.api.app:create_app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
