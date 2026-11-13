# agent-eval-gates container image: the `aeg` CLI, serving the trace viewer by
# default.
#
#   docker build -t agent-eval-gates .
#   docker run -d -p 8811:8811 -e AEG_VIEWER_API_KEY=<key> \
#       -v aeg-data:/data agent-eval-gates
#
# The viewer binds 0.0.0.0 inside the container, and `aeg traces serve`
# refuses a non-loopback host without an API key, so the container exits at
# once unless AEG_VIEWER_API_KEY is set. That is intended: traces hold prompts
# and tool data. Every route but /healthz needs the key (Authorization:
# Bearer, X-API-Key, or open /?key=<key> once in a browser).
#
# The trace store is /data/traces.db (AEG_TRACE_STORE). The image ships an
# empty store there, so a new volume starts with one; a bind mount must
# already hold a traces.db, and the process runs as uid/gid 10001, which
# needs write access to it. Any other command works too:
#
#   docker run --rm -v aeg-data:/data agent-eval-gates traces list

ARG PYTHON_IMAGE=python:3.12-slim

FROM ghcr.io/astral-sh/uv:0.9.11 AS uv

# --- builder: build the wheel and install it into /opt/venv ------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Locked runtime dependencies first: this layer is reused until uv.lock or
# pyproject.toml changes. The package itself is not installed here.
COPY pyproject.toml uv.lock README.md LICENSE .gitignore ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the package, as the same wheel a release publishes.
COPY src ./src
RUN uv build --wheel --out-dir /build/dist \
    && uv pip install --python /opt/venv/bin/python --no-deps /build/dist/*.whl

# --- runtime ------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="agent-eval-gates" \
      org.opencontainers.image.description="Tracing, LLM-as-judge release gates and a fix loop for LLM agents; serves the trace viewer by default." \
      org.opencontainers.image.source="https://github.com/himanshu22500/agent-eval-gates" \
      org.opencontainers.image.licenses="MIT"

RUN groupadd --gid 10001 aeg \
    && useradd --uid 10001 --gid 10001 --no-log-init --create-home \
       --home-dir /home/aeg --shell /usr/sbin/nologin aeg

# Same base image and path as the builder, so the venv's interpreter links
# and script shebangs resolve unchanged.
COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AEG_TRACE_STORE=/data/traces.db

# An empty store, created as the runtime user before /data becomes a volume
# (Docker seeds a new volume from the image's contents at the mount point).
RUN mkdir -p /data && chown 10001:10001 /data
USER 10001:10001
RUN python -c "from agent_eval_gates.tracing.store import TraceStore; TraceStore('/data/traces.db').close()"

WORKDIR /data
VOLUME ["/data"]
EXPOSE 8811

# /healthz never needs the API key; it answers 503 when the store is unusable.
# Overriding --port in CMD means overriding this check too.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8811/healthz', timeout=4)"]

ENTRYPOINT ["aeg"]
CMD ["traces", "serve", "--host", "0.0.0.0", "--port", "8811"]
