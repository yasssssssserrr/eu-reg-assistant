# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install locked runtime dependencies (CPU PyTorch extra optional via build arg)
ARG UV_EXTRA=""
COPY pyproject.toml uv.lock README.md ./
RUN if [ -n "$UV_EXTRA" ]; then \
      uv sync --locked --no-dev --no-install-project --extra "$UV_EXTRA"; \
    else \
      uv sync --locked --no-dev --no-install-project; \
    fi

COPY src/ src/
COPY config/ config/
COPY .streamlit/ .streamlit/
COPY docs/assets/logo.png docs/assets/logo.png
COPY data/manifest.json data/manifest.json
RUN if [ -n "$UV_EXTRA" ]; then \
      uv sync --locked --no-dev --extra "$UV_EXTRA"; \
    else \
      uv sync --locked --no-dev; \
    fi

RUN useradd --create-home --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501

CMD ["uv", "run", "--no-sync", "uvicorn", "eu_reg_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
