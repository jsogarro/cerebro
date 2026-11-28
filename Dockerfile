# Multi-stage Dockerfile for Research Platform

# Stage 1: Base dependencies
# Base image pinned by digest for reproducibility (multi-arch index).
FROM python:3.13-slim@sha256:7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50 as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv (pinned by digest)
COPY --from=ghcr.io/astral-sh/uv:latest@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 /uv /usr/local/bin/uv

# Create app directory
WORKDIR /app

# Stage 2: Development environment
FROM base as development

# Copy dependency files
COPY pyproject.toml uv.lock README.md ./
COPY scripts/install-locked.sh ./scripts/

# Install all dependencies including dev and MCP support
RUN scripts/install-locked.sh --extra dev --extra mcp

# Copy application code
COPY src/ ./src/
COPY configs/ ./configs/
COPY tests/ ./tests/
COPY alembic/ ./alembic/
COPY alembic.ini .

# Copy and set entrypoint script
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
COPY docker/roles.sql docker/apply_roles.py /docker/

# Expose ports
EXPOSE 8000

# Entrypoint runs migrations, then exec's CMD
ENTRYPOINT ["/entrypoint.sh"]

# Development command
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Stage 3: Production build
FROM base as builder

# Copy dependency files
COPY pyproject.toml uv.lock README.md ./
COPY scripts/install-locked.sh ./scripts/

# Install production dependencies (stats provides scipy/numpy; mcp provides fastmcp)
RUN scripts/install-locked.sh --extra stats --extra mcp

# Copy application code
COPY src/ ./src/

# Stage 4: Production runtime
FROM python:3.13-slim@sha256:7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50 as production

# Create non-root user
RUN groupadd -r app && useradd -r -g app app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy from builder
COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin/alembic /usr/local/bin/alembic
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY --from=builder /app/src ./src
COPY configs/ ./configs/
COPY alembic/ ./alembic/
COPY alembic.ini .
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
COPY docker/roles.sql docker/apply_roles.py /docker/

# Source snapshots outlive the container: the directory is created owned by
# `app` so a named volume mounted here inherits writable ownership.
ENV SOURCE_SNAPSHOT_DIR=/var/lib/cerebro/source_snapshots
RUN mkdir -p "$SOURCE_SNAPSHOT_DIR" && chown app:app "$SOURCE_SNAPSHOT_DIR"

# Change ownership
RUN chown -R app:app /app

# Switch to non-root user
USER app

# Expose ports
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run database migrations before starting Uvicorn
ENTRYPOINT ["/entrypoint.sh"]

# Production command: one process per pod, so none holds the secrets dumpably
# beside it (capacity comes from HPA replicas)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
