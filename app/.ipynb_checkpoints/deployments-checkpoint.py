"""
Octopus Ray Serve Deployments
=============================
Each deployment = 1 ONNX model, 1 replica per GPU, high concurrency via @serve.batch.

Architecture:
- GPU deployments: ONNX inference with dynamic batching
- Helper deployments: CPU-only processing (no GPU, no batching)

IMPORTANT: 1 session per GPU. Never share. Ray Serve handles concurrency
through async request queuing + batch aggregation.
"""

import time
import asyncio
import traceback
from typing import Any

import numpy as np
import ray
from ray import serve

from app.config_loader import get_deployment_config, get_autoscaling_config
from app.logging_setup import get_logger

logger = get_logger("deployments")


# ============================================================================
# Base GPU Deployment — inherit this for all ONNX-based endpoints
# ============================================================================

class BaseONNXDeployment:
    """
    Base class for ONNX GPU deployments.
    Handles: session init, health checks, batched inference, logging.

    Subclass and override `preprocess()` and `postprocess()` for your model.
    The `_run_inference()` method calls ONNX session.run() — override if needed.
    """

    def __init__(self, deployment_key: str):
        """
        Called once per replica (= once per GPU).
        Initializes ONNX session on the assigned GPU.
        """
        self._deployment_key = deployment_key
        self._config = get_deployment_config(deployment_key)
        self._model_path = self._config["model_path"]
        self._session = None
        self._request_count = 0
        self._error_count = 0
        self._healthy = False

        # Get GPU ID from Ray (which GPU this replica landed on)
        gpu_ids = ray.get_gpu_ids()
        self._gpu_id = gpu_ids[0] if gpu_ids else "cpu"

        logger.info(
            f"[{self._config['name']}] Initializing on GPU {self._gpu_id}",
            extra={"deployment": self._config["name"], "gpu_id": self._gpu_id,
                   "model_path": self._model_path}
        )

        self._init_onnx_session()

    def _init_onnx_session(self) -> None:
        """
        Initialize ONNX Runtime session with GPU (CUDA EP).
        Falls back to CPU if GPU not available — but logs ERROR.
        """
        try:
            import onnxruntime as ort

            # Prefer CUDA, fall back to CPU
            providers = []
            available = ort.get_available_providers()

            if "CUDAExecutionProvider" in available:
                providers.append(("CUDAExecutionProvider", {
                    "device_id": int(self._gpu_id) if self._gpu_id != "cpu" else 0,
                    "arena_extend_strategy": "kSameAsRequested",
                    "gpu_mem_limit": 4 * 1024 * 1024 * 1024,  # 4GB limit per session
                    "cudnn_conv_algo_search": "HEURISTIC",
                }))
            else:
                logger.error(
                    f"[{self._config['name']}] CUDAExecutionProvider NOT available! "
                    f"Available: {available}. Falling back to CPU.",
                    extra={"deployment": self._config["name"]}
                )

            providers.append("CPUExecutionProvider")

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 2  # conservative, avoid CPU contention
            sess_options.inter_op_num_threads = 1
            sess_options.enable_mem_pattern = True

            self._session = ort.InferenceSession(
                self._model_path,
                sess_options=sess_options,
                providers=providers
            )
            self._healthy = True

            # Log input/output names for debugging
            inputs = [inp.name for inp in self._session.get_inputs()]
            outputs = [out.name for out in self._session.get_outputs()]
            logger.info(
                f"[{self._config['name']}] ONNX session ready on GPU {self._gpu_id}. "
                f"Inputs: {inputs}, Outputs: {outputs}",
                extra={"deployment": self._config["name"], "gpu_id": self._gpu_id}
            )

        except FileNotFoundError:
            # Model file doesn't exist yet (placeholder) — serve dummy responses
            logger.warning(
                f"[{self._config['name']}] Model file not found: {self._model_path}. "
                f"Deployment will return dummy outputs until model is mounted.",
                extra={"deployment": self._config["name"]}
            )
            self._session = None
            self._healthy = True  # Still "healthy" — will serve dummy responses

        except Exception as e:
            # ONNX Runtime throws its own NoSuchFile (not FileNotFoundError)
            # Catch it gracefully so replica doesn't crash-loop
            err_str = str(e)
            if "NO_SUCHFILE" in err_str or "doesn't exist" in err_str or "No such file" in err_str:
                logger.warning(
                    f"[{self._config['name']}] Model file not found: {self._model_path}. "
                    f"Deployment will return dummy outputs until model is mounted.",
                    extra={"deployment": self._config["name"]}
                )
                self._session = None
                self._healthy = True
            else:
                logger.error(
                    f"[{self._config['name']}] Failed to init ONNX session: {e}",
                    extra={"deployment": self._config["name"], "error_type": type(e).__name__},
                    exc_info=True
                )
                self._healthy = False
                raise

    def check_health(self) -> None:
        """
        Ray Serve health check. Called periodically.
        Raises exception if unhealthy → Ray will restart the replica.
        """
        if not self._healthy:
            raise RuntimeError(
                f"[{self._config['name']}] Unhealthy: session not initialized"
            )

    def preprocess(self, raw_inputs: list[dict]) -> dict[str, np.ndarray]:
        """
        Convert a batch of raw request dicts into ONNX input tensors.
        Override in subclass for your model's input format.

        Args:
            raw_inputs: List of dicts from client requests.
        Returns:
            Dict of {input_name: np.ndarray} ready for session.run()
        """
        # ---- PLACEHOLDER: Replace with your actual preprocessing ----
        # Example: stack "data" fields into a batch tensor
        batch = np.stack([
            np.array(inp.get("data", np.zeros((1, 80, 400), dtype=np.float32)),
                     dtype=np.float32)
            for inp in raw_inputs
        ])
        # Return dict matching your ONNX model's input names
        return {"input": batch}

    def postprocess(self, outputs: list[np.ndarray], batch_size: int) -> list[dict]:
        """
        Convert ONNX output tensors into per-request response dicts.
        Override in subclass for your model's output format.

        Args:
            outputs: List of np.ndarrays from session.run()
            batch_size: Number of requests in the batch
        Returns:
            List of response dicts, one per request.
        """
        # ---- PLACEHOLDER: Replace with your actual postprocessing ----
        # Example: first output is embeddings, split by batch dim
        if outputs and len(outputs) > 0:
            results = outputs[0]  # shape: (batch, dim)
            return [{"embedding": results[i].tolist()} for i in range(batch_size)]
        return [{"embedding": []} for _ in range(batch_size)]

    def _run_inference(self, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        """
        Run ONNX inference. Override if you need custom run logic.
        """
        if self._session is None:
            # No model loaded — return dummy
            batch_size = list(feed_dict.values())[0].shape[0]
            return [np.zeros((batch_size, 256), dtype=np.float32)]

        output_names = [out.name for out in self._session.get_outputs()]
        return self._session.run(output_names, feed_dict)

    @serve.batch(
        max_batch_size=16,       # overridden per-deployment via config
        batch_wait_timeout_s=0.01
    )
    async def handle_batch(self, requests: list[dict]) -> list[dict]:
        """
        Core batched inference handler.
        Ray Serve's @serve.batch collects concurrent requests, calls this
        with a list. We preprocess → infer → postprocess → return list.
        """
        batch_size = len(requests)
        start = time.perf_counter()

        try:
            # Preprocess (sync, usually fast)
            feed_dict = self.preprocess(requests)

            # Run ONNX inference in thread pool (blocking call)
            loop = asyncio.get_event_loop()
            outputs = await loop.run_in_executor(
                None, self._run_inference, feed_dict
            )

            # Postprocess
            results = self.postprocess(outputs, batch_size)

            latency_ms = (time.perf_counter() - start) * 1000
            self._request_count += batch_size

            logger.info(
                f"[{self._config['name']}] Batch inference: {batch_size} items, "
                f"{latency_ms:.1f}ms",
                extra={
                    "deployment": self._config["name"],
                    "batch_size": batch_size,
                    "latency_ms": round(latency_ms, 2),
                    "gpu_id": self._gpu_id,
                    "total_served": self._request_count,
                }
            )
            return results

        except Exception as e:
            self._error_count += 1
            logger.error(
                f"[{self._config['name']}] Batch inference FAILED: {e}",
                extra={
                    "deployment": self._config["name"],
                    "batch_size": batch_size,
                    "error_type": type(e).__name__,
                    "gpu_id": self._gpu_id,
                },
                exc_info=True,
            )
            # Return error for each request in the batch
            return [{"error": str(e)} for _ in range(batch_size)]

    async def __call__(self, request_data: dict) -> dict:
        """
        Single request entry point. Gets batched automatically by @serve.batch.
        """
        return await self.handle_batch(request_data)


# ============================================================================
# Concrete GPU Deployments — one class per endpoint
# ============================================================================
# Override preprocess/postprocess for your actual models.
# The __init__ wires to the right config key.
# ============================================================================

@serve.deployment(
    name="Octopus_API_1",
    health_check_period_s=10,
    health_check_timeout_s=5,
    graceful_shutdown_timeout_s=20,
)
class OctopusAPI1(BaseONNXDeployment):
    """Primary inference endpoint (e.g., speaker verification)."""

    def __init__(self):
        super().__init__("octopus_api_1")

    # Override preprocess/postprocess for your actual model:
    # def preprocess(self, raw_inputs): ...
    # def postprocess(self, outputs, batch_size): ...


@serve.deployment(
    name="Octopus_API_2",
    health_check_period_s=10,
    health_check_timeout_s=5,
    graceful_shutdown_timeout_s=20,
)
class OctopusAPI2(BaseONNXDeployment):
    """Embedding endpoint (e.g., WavLM feature extraction)."""

    def __init__(self):
        super().__init__("octopus_api_2")


@serve.deployment(
    name="Octopus_API_3",
    health_check_period_s=10,
    health_check_timeout_s=5,
    graceful_shutdown_timeout_s=20,
)
class OctopusAPI3(BaseONNXDeployment):
    """Scoring endpoint (e.g., anti-spoof scoring)."""

    def __init__(self):
        super().__init__("octopus_api_3")


# ============================================================================
# Helper Deployments — CPU only, no GPU, no batching
# ============================================================================

@serve.deployment(
    name="Octopus_Helper_1",
    health_check_period_s=10,
    health_check_timeout_s=5,
    num_replicas=2,
    ray_actor_options={"num_gpus": 0, "num_cpus": 1},
)
class OctopusHelper1:
    """Audio preprocessing helper (resample, VAD, normalization, etc.)."""

    def __init__(self):
        logger.info("[Octopus_Helper_1] Initialized (CPU-only)")
        self._healthy = True

    def check_health(self) -> None:
        if not self._healthy:
            raise RuntimeError("Helper_1 unhealthy")

    async def __call__(self, request_data: dict) -> dict:
        """
        PLACEHOLDER: Implement your preprocessing logic here.
        Example: resample audio, run VAD, normalize, etc.
        """
        start = time.perf_counter()
        try:
            # ---- YOUR PREPROCESSING CODE HERE ----
            result = {
                "status": "preprocessed",
                "input_keys": list(request_data.keys()),
                "processed": True,
            }
            latency_ms = (time.perf_counter() - start) * 1000
            logger.info(f"[Octopus_Helper_1] Processed in {latency_ms:.1f}ms")
            return result
        except Exception as e:
            logger.error(f"[Octopus_Helper_1] Error: {e}", exc_info=True)
            return {"error": str(e)}


@serve.deployment(
    name="Octopus_Helper_2",
    health_check_period_s=10,
    health_check_timeout_s=5,
    num_replicas=2,
    ray_actor_options={"num_gpus": 0, "num_cpus": 1},
)
class OctopusHelper2:
    """Post-processing helper (aggregation, decision logic, etc.)."""

    def __init__(self):
        logger.info("[Octopus_Helper_2] Initialized (CPU-only)")
        self._healthy = True

    def check_health(self) -> None:
        if not self._healthy:
            raise RuntimeError("Helper_2 unhealthy")

    async def __call__(self, request_data: dict) -> dict:
        """
        PLACEHOLDER: Implement your postprocessing logic here.
        Example: aggregate scores, apply thresholds, format output.
        """
        start = time.perf_counter()
        try:
            # ---- YOUR POSTPROCESSING CODE HERE ----
            result = {
                "status": "postprocessed",
                "input_keys": list(request_data.keys()),
                "decision": "accept",
            }
            latency_ms = (time.perf_counter() - start) * 1000
            logger.info(f"[Octopus_Helper_2] Processed in {latency_ms:.1f}ms")
            return result
        except Exception as e:
            logger.error(f"[Octopus_Helper_2] Error: {e}", exc_info=True)
            return {"error": str(e)}


# ============================================================================
# Deployment Builder — creates serve apps with proper config
# ============================================================================

def build_gpu_deployment(deployment_cls, config_key: str):
    """
    Apply config from YAML to a GPU deployment class.
    Sets autoscaling, ray_actor_options, max_ongoing_requests.
    """
    dep_cfg = get_deployment_config(config_key)
    auto_cfg = get_autoscaling_config()
    actor_opts = dep_cfg.get("ray_actor_options", {"num_gpus": 1.0, "num_cpus": 1})

    return deployment_cls.options(
        ray_actor_options=actor_opts,
        max_ongoing_requests=dep_cfg.get("max_ongoing_requests", 64),
        autoscaling_config={
            "min_replicas": auto_cfg.get("min_replicas", 1),
            "max_replicas": auto_cfg.get("max_replicas", 8),
            "target_ongoing_requests": auto_cfg.get("target_ongoing_requests", 8),
            "upscale_delay_s": auto_cfg.get("upscale_delay_s", 10),
            "downscale_delay_s": auto_cfg.get("downscale_delay_s", 60),
            "smoothing_factor": auto_cfg.get("smoothing_factor", 0.5),
        },
    )