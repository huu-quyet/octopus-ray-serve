#!/bin/bash
# ============================================================================
# Octopus Entrypoint — Smart head/worker detection
# ============================================================================
# Environment variables:
#   OCTOPUS_ROLE=head|worker       (required)
#   OCTOPUS_HEAD_ADDRESS=<ip>:26379 (required for workers)
#   OCTOPUS_CONFIG=/app/config.yaml (optional, default shown)
#   OCTOPUS_NUM_GPUS=auto          (auto-detect or override)
#   OCTOPUS_NUM_CPUS=auto          (auto-detect or override)
# ============================================================================

set -euo pipefail

ROLE="${OCTOPUS_ROLE:-head}"
HEAD_ADDRESS="${OCTOPUS_HEAD_ADDRESS:-}"
CONFIG="${OCTOPUS_CONFIG:-/config/config.yaml}"
NUM_GPUS="${OCTOPUS_NUM_GPUS:-auto}"
NUM_CPUS="${OCTOPUS_NUM_CPUS:-auto}"

echo "============================================"
echo " Octopus Ray Serve — Starting as ${ROLE}"
echo " Config: ${CONFIG}"
echo "============================================"

# Validate config file exists (must be mounted from host)
if [ ! -f "$CONFIG" ]; then
    echo "============================================"
    echo " FATAL: Config file not found: ${CONFIG}"
    echo ""
    echo " Config must be mounted from host, NOT baked into the image."
    echo " Fix: Add volume mount in docker-compose.yaml or docker run:"
    echo "   -v /path/to/config.yaml:/config/config.yaml:ro"
    echo "============================================"
    exit 1
fi
echo "[INIT] Config file found: ${CONFIG}"

# Build Ray start command
RAY_CMD="ray start --block"

# GPU/CPU resource flags
if [ "$NUM_GPUS" != "auto" ]; then
    RAY_CMD="$RAY_CMD --num-gpus=$NUM_GPUS"
fi
if [ "$NUM_CPUS" != "auto" ]; then
    RAY_CMD="$RAY_CMD --num-cpus=$NUM_CPUS"
fi

if [ "$ROLE" = "head" ]; then
    echo "[HEAD] Starting Ray head node..."
    RAY_CMD="$RAY_CMD --head --port=26379 --dashboard-host=0.0.0.0 --dashboard-port=8265"
    $RAY_CMD &
    RAY_PID=$!

    # Wait for Ray to be ready
    echo "[HEAD] Waiting for Ray to start..."
    sleep 5
    ray status || { echo "[HEAD] ERROR: Ray failed to start"; exit 1; }

    echo "[HEAD] Ray head ready. Starting Octopus Serve..."
    python3 /app/serve_entry.py &
    SERVE_PID=$!

    # Trap signals for graceful shutdown
    trap "echo '[HEAD] Shutting down...'; kill $SERVE_PID $RAY_PID 2>/dev/null; ray stop; exit 0" SIGTERM SIGINT

    # Wait for either process to exit
    wait -n $RAY_PID $SERVE_PID
    echo "[HEAD] A process exited. Shutting down..."
    kill $SERVE_PID $RAY_PID 2>/dev/null || true
    exit 1

elif [ "$ROLE" = "worker" ]; then
    if [ -z "$HEAD_ADDRESS" ]; then
        echo "[WORKER] ERROR: OCTOPUS_HEAD_ADDRESS is required for workers"
        echo "[WORKER] Example: OCTOPUS_HEAD_ADDRESS=ray-head:26379"
        exit 1
    fi

    echo "[WORKER] Connecting to head at ${HEAD_ADDRESS}..."
    RAY_CMD="$RAY_CMD --address=${HEAD_ADDRESS}"

    # Retry connection (head might not be ready yet)
    MAX_RETRIES=30
    RETRY=0
    while [ $RETRY -lt $MAX_RETRIES ]; do
        if $RAY_CMD 2>/dev/null; then
            echo "[WORKER] Connected to Ray cluster!"
            break
        fi
        RETRY=$((RETRY + 1))
        echo "[WORKER] Retry $RETRY/$MAX_RETRIES — waiting for head..."
        sleep 5
    done

    if [ $RETRY -eq $MAX_RETRIES ]; then
        echo "[WORKER] ERROR: Could not connect to head at ${HEAD_ADDRESS}"
        exit 1
    fi

    # Worker just runs Ray — no serve entry needed (head manages deployments)
    # Block forever
    trap "echo '[WORKER] Shutting down...'; ray stop; exit 0" SIGTERM SIGINT
    tail -f /dev/null

else
    echo "ERROR: OCTOPUS_ROLE must be 'head' or 'worker', got '${ROLE}'"
    exit 1
fi