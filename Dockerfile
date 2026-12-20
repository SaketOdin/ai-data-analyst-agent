# syntax=docker/dockerfile:1.7
# ---- build stage: build wheels once, keep the runtime image small ----
FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY daa ./daa
RUN pip wheel --wheel-dir /wheels ".[png,postgres]"

# ---- runtime stage ----
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    DAA_ENV=prod DAA_DATA_DIR=/var/lib/daa MPLBACKEND=Agg
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /var/lib/daa && chown app:app /var/lib/daa
WORKDIR /srv
COPY --from=builder /wheels /wheels
RUN pip install /wheels/* && rm -rf /wheels
COPY data/sample ./data/sample
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"
CMD ["uvicorn", "--factory", "daa.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
