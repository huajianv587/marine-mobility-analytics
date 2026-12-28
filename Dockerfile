# Reproducible runtime for marine-mobility-analytics.
#
#   docker build -t marine-mobility-analytics .
#   docker run --rm marine-mobility-analytics            # test suite
#   docker run --rm marine-mobility-analytics marine-mobility info
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" \
#       -v "$PWD/figures:/app/figures" \
#       marine-mobility-analytics python run_v12_analysis.py
#
# AIS samples are never baked into the image (data/ is git-ignored and
# docker-ignored); mount data/ or run the download command inside the
# container. The image runs as a non-root user.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Pinned dependencies first for layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY *.py ./
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/
COPY docs/ ./docs/
COPY config.example.json ./
RUN pip install --no-cache-dir -e . --no-deps \
    && mkdir -p data results figures \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

# Default: verify the installation by running the full test suite.
CMD ["python", "-m", "pytest", "-q"]
