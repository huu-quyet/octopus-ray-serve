"""
Octopus Main Application
=========================
FastAPI ingress running on Ray Serve.
All routes, middleware, health checks, rate limiting.

This is the single entry point. Ray Serve binds this to HTTP.
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager

import ray
from ray import serve
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config_loader import (
    load_config, get_deployment_config, get_config_version,
    start_config_watcher, register_reload_callback,
)
from app.logging_setup import setup_logging, get_logger
from app.rate_limiter import RateLimiter
from app.token_store import (
    load_tokens, start_token_watcher, validate_token,
    is_auth_enabled, get_token_version, get_token_count,
    list_token_prefixes, add_token, remove_token,
)
from app.deployments import (
    OctopusAPI1, OctopusAPI2, OctopusAPI3,
    OctopusHelper1, OctopusHelper2,
    build_gpu_deployment,
)

# ---------------------------------------------------------------------------
# Initialize logging first
# ---------------------------------------------------------------------------
cfg = load_config()
log_cfg = cfg.get("logging", {})
setup_logging(
    level=log_cfg.get("level", "INFO"),
    log_format=log_cfg.get("format", "json"),
    log_file=log_cfg.get("log_file"),
)
logger = get_logger("main")


# ---------------------------------------------------------------------------
# FastAPI lifespan — init/cleanup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown hooks."""
    logger.info("Octopus API starting up")

    # 1. Start config hot-reload watcher (polls every 5s, daemon thread)
    start_config_watcher(interval_s=5.0)
    logger.info("Config hot-reload watcher started")

    # 2. Load user tokens + start token file watcher
    load_tokens()
    start_token_watcher(interval_s=5.0)
    logger.info(
        f"Token store initialized: {get_token_count()} tokens, "
        f"auth={'ENABLED' if is_auth_enabled() else 'DISABLED (no tokens file)'}"
    )

    # 3. Initialize rate limiter (auto-registers for config reload)
    app.state.rate_limiter = RateLimiter()

    # 4. Background task: periodic rate limiter cleanup
    async def _cleanup_loop():
        while True:
            await asyncio.sleep(600)  # every 10 min
            try:
                await app.state.rate_limiter.cleanup_stale()
            except Exception as e:
                logger.error(f"Rate limiter cleanup error: {e}", exc_info=True)

    cleanup_task = asyncio.create_task(_cleanup_loop())
    logger.info("Octopus API ready to serve")

    yield

    cleanup_task.cancel()
    logger.info("Octopus API shutting down")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Octopus API",
    version="1.0.0",
    description="Octopus AI Inference Platform — Ray Serve + ONNX",
    lifespan=lifespan,
)

# CORS — adjust for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down in production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth + Rate Limiting Middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def auth_and_rate_limit_middleware(request: Request, call_next) -> Response:
    """
    Combined auth + rate limiting middleware.
    Order: Token Auth → Global Rate Limit → Per-User Rate Limit → Route.

    Token auth:
      - If tokens.txt is loaded (auth enabled): X-API-Key must be in the file.
      - If no tokens.txt (auth disabled): all requests pass (no key needed).
      - This allows gradual rollout: deploy first, add tokens.txt later.

    Rate limiting:
      - Global burst limit across all users.
      - Per-user tier limits extracted from the validated token.
    """
    # Skip non-API endpoints (health, config, token admin)
    if request.url.path in (
        "/health", "/metrics", "/",
        "/config/status", "/config/reload",
        "/tokens/status", "/tokens/reload", "/tokens/list",
    ):
        return await call_next(request)

    api_key = request.headers.get("X-API-Key")

    # ---- STEP 1: Token Authentication ----
    if not validate_token(api_key):
        # Auth is enabled but token is missing or not in the allowed set
        logger.warning(
            "Auth denied: invalid or missing token",
            extra={
                "path": request.url.path,
                "token_prefix": (api_key[:8] + "...") if api_key else "none",
            }
        )
        return JSONResponse(
            status_code=401,
            content={
                "error": "Unauthorized",
                "detail": "Invalid or missing API key. Provide a valid X-API-Key header.",
            },
        )

    # ---- STEP 2: Global Rate Limit ----
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    if not await rate_limiter.check_global():
        logger.warning("Global rate limit exceeded", extra={"path": request.url.path})
        return JSONResponse(
            status_code=429,
            content={"error": "Global rate limit exceeded. Try again later."},
            headers={"Retry-After": "1"},
        )

    # ---- STEP 3: Per-User Tier Rate Limit ----
    allowed, tier, info = await rate_limiter.check_user(api_key)
    if not allowed:
        logger.warning(
            f"User rate limit exceeded: {info}",
            extra={"user_tier": tier, "path": request.url.path},
        )
        return JSONResponse(
            status_code=429,
            content={
                "error": "Rate limit exceeded",
                "tier": tier,
                "detail": info.get("reason", "unknown"),
            },
            headers={"Retry-After": "5"},
        )

    # ---- Attach metadata ----
    request.state.user_tier = tier
    request.state.request_id = str(uuid.uuid4())[:12]
    request.state.api_key = api_key

    try:
        response = await call_next(request)
        return response
    finally:
        await rate_limiter.release_concurrency(api_key)


# ---------------------------------------------------------------------------
# Request Logging Middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def logging_middleware(request: Request, call_next) -> Response:
    """Log every request with timing."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000

    request_id = getattr(request.state, "request_id", "n/a")
    logger.info(
        f"{request.method} {request.url.path} → {response.status_code} "
        f"({latency_ms:.1f}ms)",
        extra={
            "request_id": request_id,
            "latency_ms": round(latency_ms, 2),
        },
    )
    return response


# ---------------------------------------------------------------------------
# Health & Info Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {"service": "Octopus API", "version": "1.0.0", "status": "running"}


@app.get("/health")
async def health():
    """Cluster-level health check — includes config version for observability."""
    try:
        # Check Ray is connected
        if not ray.is_initialized():
            raise RuntimeError("Ray not initialized")
        resources = ray.cluster_resources()
        return {
            "status": "healthy",
            "ray_connected": True,
            "cluster_gpus": resources.get("GPU", 0),
            "cluster_cpus": resources.get("CPU", 0),
            "cluster_nodes": len(ray.nodes()),
            "config_version": get_config_version(),
            "auth_enabled": is_auth_enabled(),
            "token_count": get_token_count(),
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": str(e)},
        )


@app.get("/config/status")
async def config_status():
    """
    Show current config version and hot-reload status.
    Useful for DevOps to verify config propagated after edit.
    """
    try:
        cfg = load_config()
        return {
            "config_version": get_config_version(),
            "rate_limit_tiers": list(cfg.get("rate_limit", {}).get("tiers", {}).keys()),
            "deployments": list(cfg.get("deployments", {}).keys()),
            "global_rps": cfg.get("rate_limit", {}).get("global", {}).get("requests_per_second"),
            "hot_reload": "active",
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/config/reload")
async def config_reload():
    """
    Manual config reload trigger.
    Use this when you need IMMEDIATE reload (not waiting for 5s poll).
    Hot-reload watcher handles normal cases automatically.
    """
    try:
        old_version = get_config_version()
        load_config(force=True)
        new_version = get_config_version()
        return {
            "status": "reloaded",
            "old_version": old_version,
            "new_version": new_version,
            "changed": old_version != new_version,
        }
    except Exception as e:
        logger.error(f"Manual config reload failed: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


# ---------------------------------------------------------------------------
# Token Management Endpoints
# ---------------------------------------------------------------------------
@app.get("/tokens/status")
async def tokens_status():
    """
    Show token store status: count, auth enabled, version.
    Does NOT expose actual tokens — only prefixes via /tokens/list.
    """
    return {
        "auth_enabled": is_auth_enabled(),
        "token_count": get_token_count(),
        "token_version": get_token_version(),
        "hot_reload": "active",
    }


@app.post("/tokens/reload")
async def tokens_reload():
    """Force immediate reload of tokens.txt."""
    try:
        old_count = get_token_count()
        old_version = get_token_version()
        load_tokens(force=True)
        return {
            "status": "reloaded",
            "old_count": old_count,
            "new_count": get_token_count(),
            "old_version": old_version,
            "new_version": get_token_version(),
        }
    except Exception as e:
        logger.error(f"Token reload failed: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/tokens/list")
async def tokens_list():
    """
    List token prefixes (first 8 chars) + tiers.
    NEVER exposes full tokens. For admin/audit use.
    """
    return {
        "auth_enabled": is_auth_enabled(),
        "token_count": get_token_count(),
        "tokens": list_token_prefixes(),
    }


# ---------------------------------------------------------------------------
# Deployment Handles — lazy-initialized references to Ray Serve deployments
# ---------------------------------------------------------------------------
# These get the handles to Ray Serve deployments. Requests are forwarded
# to the appropriate GPU/CPU replica automatically.

def _get_handle(deployment_name: str):
    """Get Ray Serve deployment handle by name."""
    return serve.get_deployment_handle(deployment_name)


# ---------------------------------------------------------------------------
# API Routes — GPU Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/v1/predict")
async def api_predict(request: Request):
    """
    Octopus_API_1: Primary inference (e.g., speaker verification).
    Body: JSON with your model's input data.
    """
    try:
        body = await request.json()
        handle = _get_handle("Octopus_API_1")
        result = await handle.remote(body)
        return {"request_id": request.state.request_id, "result": result}
    except Exception as e:
        logger.error(f"API_1 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/embed")
async def api_embed(request: Request):
    """
    Octopus_API_2: Embedding extraction (e.g., WavLM features).
    """
    try:
        body = await request.json()
        handle = _get_handle("Octopus_API_2")
        result = await handle.remote(body)
        return {"request_id": request.state.request_id, "result": result}
    except Exception as e:
        logger.error(f"API_2 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/score")
async def api_score(request: Request):
    """
    Octopus_API_3: Scoring (e.g., anti-spoof scoring).
    """
    try:
        body = await request.json()
        handle = _get_handle("Octopus_API_3")
        result = await handle.remote(body)
        return {"request_id": request.state.request_id, "result": result}
    except Exception as e:
        logger.error(f"API_3 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# API Routes — Helper Endpoints (CPU)
# ---------------------------------------------------------------------------
@app.post("/api/v1/preprocess")
async def api_preprocess(request: Request):
    """
    Octopus_Helper_1: Audio preprocessing.
    """
    try:
        body = await request.json()
        handle = _get_handle("Octopus_Helper_1")
        result = await handle.remote(body)
        return {"request_id": request.state.request_id, "result": result}
    except Exception as e:
        logger.error(f"Helper_1 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/postprocess")
async def api_postprocess(request: Request):
    """
    Octopus_Helper_2: Post-processing / decision logic.
    """
    try:
        body = await request.json()
        handle = _get_handle("Octopus_Helper_2")
        result = await handle.remote(body)
        return {"request_id": request.state.request_id, "result": result}
    except Exception as e:
        logger.error(f"Helper_2 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Pipeline Example — chaining helpers + GPU inference
# ---------------------------------------------------------------------------
@app.post("/api/v1/pipeline")
async def api_pipeline(request: Request):
    """
    Example: Full pipeline — preprocess → infer → postprocess.
    Shows how to chain deployments.
    """
    try:
        body = await request.json()

        # Step 1: Preprocess (CPU)
        h1 = _get_handle("Octopus_Helper_1")
        preprocessed = await h1.remote(body)

        # Step 2: Infer (GPU)
        h_api = _get_handle("Octopus_API_1")
        inference_result = await h_api.remote(preprocessed)

        # Step 3: Postprocess (CPU)
        h2 = _get_handle("Octopus_Helper_2")
        final = await h2.remote(inference_result)

        return {"request_id": request.state.request_id, "result": final}
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Ray Serve Application Composition
# ---------------------------------------------------------------------------
# This is the entry point for `serve run` or programmatic deployment.

def build_serve_app():
    """
    Build and return the Ray Serve application.
    Called by serve_entry.py at startup.
    """
    # Build GPU deployments with config-driven autoscaling
    api1 = build_gpu_deployment(OctopusAPI1, "octopus_api_1")
    api2 = build_gpu_deployment(OctopusAPI2, "octopus_api_2")
    api3 = build_gpu_deployment(OctopusAPI3, "octopus_api_3")

    # Helpers are already configured via decorators
    helper1 = OctopusHelper1
    helper2 = OctopusHelper2

    # Bind the ingress (FastAPI app routes to deployment handles)
    # Ray Serve uses the @serve.ingress decorator pattern:
    ingress = OctopusIngress.bind(
        api1.bind(), api2.bind(), api3.bind(),
        helper1.bind(), helper2.bind(),
    )
    return ingress


@serve.deployment(
    name="Octopus_Ingress",
    num_replicas=2,  # Multiple ingress replicas for high throughput
    ray_actor_options={"num_gpus": 0, "num_cpus": 1},
)
@serve.ingress(app)
class OctopusIngress:
    """
    FastAPI ingress for Ray Serve.
    All HTTP requests land here, get routed to deployments.
    """

    def __init__(self, api1, api2, api3, helper1, helper2):
        # Store handles for optional direct access
        # (Routes use serve.get_deployment_handle() for flexibility)
        self._api1 = api1
        self._api2 = api2
        self._api3 = api3
        self._helper1 = helper1
        self._helper2 = helper2
        logger.info("Octopus Ingress initialized with all deployment handles")