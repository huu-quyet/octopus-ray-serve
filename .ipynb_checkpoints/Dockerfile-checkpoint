# ============================================================================
# Octopus Serve — Production Dockerfile
# ============================================================================
# Multi-stage build. NVIDIA CUDA base for GPU inference.
# Supports both head and worker roles via entrypoint.sh.
#
# IMPORTANT: config.yaml is NOT baked into the image.
#   → Mount from host: -v /path/to/config.yaml:/config/config.yaml:ro
#   → Config changes take effect via hot-reload (no restart needed).
#   → Image is immutable; config is external. This is the correct pattern.
# ============================================================================

FROM vllm/vllm-openai:v0.9.1 AS base

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# System dependencies + inotify-tools for config file watcher
#RUN apt-get update && apt-get install -y --no-install-recommends \
#    python3.11 python3.11-venv python3-pip \
#    curl wget git inotify-tools \
#    && rm -rf /var/lib/apt/lists/* \
#    && ln -sf /usr/bin/python3.11 /usr/bin/python

# ---- Python dependencies ----
FROM base AS deps

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---- Application ----
FROM deps AS app

# Copy application code ONLY (no config — config lives on host)
COPY app/ /app/app/
COPY serve_entry.py /app/
COPY entrypoint.sh /app/entrypoint.sh

# Make entrypoint executable
RUN chmod +x /app/entrypoint.sh

# Create directories (config + models + logs are all mounted from host)
RUN mkdir -p /var/log/octopus /models /config

# Default env vars
# OCTOPUS_CONFIG points to the MOUNTED config, not a baked-in copy
ENV OCTOPUS_ROLE=head
ENV OCTOPUS_CONFIG=/config/config.yaml
ENV OCTOPUS_TOKENS=/config/tokens.txt

# Ports: Ray GCS (26379), Dashboard (8265), Serve HTTP (8000)
EXPOSE 26379 8265 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]