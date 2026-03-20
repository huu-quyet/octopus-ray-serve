"""
Octopus Serve Entry Point
==========================
Starts Ray Serve with all deployments.
Run this AFTER Ray cluster is up (head + workers).

Usage:
    python serve_entry.py                    # default config
    OCTOPUS_CONFIG=/path/config.yaml python serve_entry.py
"""

import sys
import ray
from ray import serve

from app.config_loader import load_config, get_cluster_config
from app.logging_setup import setup_logging, get_logger
from app.main import build_serve_app


def main():
    # Load config
    cfg = load_config()
    log_cfg = cfg.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_format=log_cfg.get("format", "json"),
        log_file=log_cfg.get("log_file"),
    )
    logger = get_logger("entry")

    cluster_cfg = get_cluster_config()
    head_cfg = cluster_cfg.get("head", {})
    serve_port = head_cfg.get("serve_port", 8000)

    # Connect to existing Ray cluster (started by entrypoint.sh)
    logger.info("Connecting to Ray cluster...")
    try:
        ray.init(address="auto", namespace="octopus")
    except Exception as e:
        logger.error(f"Failed to connect to Ray cluster: {e}")
        logger.info("Starting Ray locally (single-node mode)...")
        ray.init(namespace="octopus")

    # Log cluster resources
    resources = ray.cluster_resources()
    logger.info(
        f"Ray cluster connected. "
        f"CPUs: {resources.get('CPU', 0)}, "
        f"GPUs: {resources.get('GPU', 0)}, "
        f"Nodes: {len(ray.nodes())}"
    )

    # Start Ray Serve
    logger.info(f"Starting Ray Serve on port {serve_port}...")
    serve.start(
        http_options={
            "host": "0.0.0.0",
            "port": serve_port,
        }
    )

    # Deploy all services
    logger.info("Deploying Octopus services...")
    try:
        serve_app = build_serve_app()
        serve.run(serve_app, name="octopus", route_prefix="/")
        logger.info(
            f"✅ Octopus API live at http://0.0.0.0:{serve_port}\n"
            f"   Endpoints:\n"
            f"     POST /api/v1/predict      (Octopus_API_1 — GPU)\n"
            f"     POST /api/v1/embed        (Octopus_API_2 — GPU)\n"
            f"     POST /api/v1/score        (Octopus_API_3 — GPU)\n"
            f"     POST /api/v1/preprocess   (Octopus_Helper_1 — CPU)\n"
            f"     POST /api/v1/postprocess  (Octopus_Helper_2 — CPU)\n"
            f"     POST /api/v1/pipeline     (Full pipeline)\n"
            f"     GET  /health\n"
            f"   Dashboard: http://0.0.0.0:{head_cfg.get('dashboard_port', 8265)}"
        )
    except Exception as e:
        logger.error(f"Failed to deploy: {e}", exc_info=True)
        sys.exit(1)

    # Block forever (serve runs in background)
    import signal
    signal.pause()


if __name__ == "__main__":
    main()
