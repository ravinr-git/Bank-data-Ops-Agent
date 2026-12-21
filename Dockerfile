# Bank Data Ops Agent: API + static front end in one small image.
#
#   docker compose up --build          (reads secrets from .env at RUN time)
#
# Secrets never enter the image: .env is excluded by .dockerignore and settings are
# read from environment variables when the container starts. The DuckDB file is
# generated at build time from a fixed seed, so every image has the same data.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root user that owns the app directory (so it can write data/ at build time).
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser app/ app/
COPY --chown=appuser:appuser scripts/ scripts/

USER appuser

# Build data/bank.duckdb + data/injected_issues.json (deterministic, seed 42).
RUN python scripts/generate_data.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"

# One worker on purpose: conversation memory (MemorySaver) lives in process memory,
# so a second worker would not see the first worker's threads.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
