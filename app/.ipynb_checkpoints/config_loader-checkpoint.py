"""
Octopus Config Loader — Hot-Reloadable
=======================================
Loads config.yaml and automatically reloads when file changes.

Design:
  - Config is loaded once at startup, then watched for changes.
  - On file change (mtime check every N seconds), config is atomically swapped.
  - Consumers get the LATEST config on every call — no caching, no stale data.
  - Callbacks notify subsystems (rate limiter, etc.) to refresh their state.
  - Thread-safe via threading.Lock for the atomic swap.

WHY hot-reload?
  - config.yaml lives OUTSIDE Docker (mounted from host).
  - DevOps edits config on host → changes propagate without container restart.
  - Rate limits, tier definitions, batch params can change at runtime.
  - GPU scaling is handled by Ray (auto-detect), NOT by config.
"""

import os
import time
import threading
from pathlib import Path
from typing import Callable

import yaml

from app.logging_setup import get_logger

logger = get_logger("config")

# ============================================================================
# Config State — module-level singleton
# ============================================================================

_CONFIG: dict | None = None
_CONFIG_LOCK = threading.Lock()
_CONFIG_PATH = os.environ.get("OCTOPUS_CONFIG", "/config/config.yaml")
_CONFIG_MTIME: float = 0.0           # last known mtime of config file
_CONFIG_VERSION: int = 0              # incremented on every reload
_RELOAD_CALLBACKS: list[Callable] = []  # called after each reload
_WATCHER_STARTED = False


def load_config(path: str | None = None, force: bool = False) -> dict:
    """
    Load config from YAML file.

    First call: always loads from disk.
    Subsequent calls: returns cached config unless force=True.
    Hot-reload watcher handles automatic refresh — callers don't need force.

    Args:
        path: Override config file path (used for testing).
        force: Force re-read from disk (used by watcher).
    Returns:
        Parsed config dict.
    Raises:
        FileNotFoundError: If config file doesn't exist.
    """
    global _CONFIG, _CONFIG_MTIME, _CONFIG_VERSION

    # Fast path: return cached config
    if _CONFIG is not None and not force and path is None:
        return _CONFIG

    config_path = Path(path or _CONFIG_PATH)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}. "
            f"Mount config.yaml from host: -v ./config.yaml:/config/config.yaml:ro"
        )

    with _CONFIG_LOCK:
        try:
            with open(config_path, "r") as f:
                new_config = yaml.safe_load(f)

            if new_config is None:
                logger.error(f"Config file is empty or invalid YAML: {config_path}")
                if _CONFIG is not None:
                    logger.warning("Keeping previous valid config")
                    return _CONFIG
                raise ValueError(f"Empty config: {config_path}")

            # Validate required top-level keys
            required_keys = ["deployments", "rate_limit"]
            missing = [k for k in required_keys if k not in new_config]
            if missing:
                logger.error(f"Config missing required keys: {missing}")
                if _CONFIG is not None:
                    logger.warning("Keeping previous valid config")
                    return _CONFIG
                raise KeyError(f"Missing required config keys: {missing}")

            # Atomic swap
            old_version = _CONFIG_VERSION
            _CONFIG = new_config
            _CONFIG_MTIME = config_path.stat().st_mtime
            _CONFIG_VERSION += 1

            if old_version == 0:
                logger.info(
                    f"Config loaded (v{_CONFIG_VERSION}) from {config_path}",
                    extra={"config_version": _CONFIG_VERSION}
                )
            else:
                logger.info(
                    f"Config HOT-RELOADED (v{_CONFIG_VERSION}) from {config_path}",
                    extra={"config_version": _CONFIG_VERSION}
                )

        except (yaml.YAMLError, ValueError, KeyError) as e:
            logger.error(f"Config load/validation failed: {e}", exc_info=True)
            if _CONFIG is not None:
                logger.warning("Keeping previous valid config (hot-reload failed safely)")
                return _CONFIG
            raise

    return _CONFIG


def get_config_version() -> int:
    """Get current config version number. Useful for cache invalidation."""
    return _CONFIG_VERSION


# ============================================================================
# Hot-Reload Watcher
# ============================================================================

def register_reload_callback(callback: Callable[[], None]) -> None:
    """
    Register a callback to be invoked after each config hot-reload.
    Used by subsystems (rate limiter, etc.) to refresh their config references.

    Callback must be synchronous. For async work, schedule it inside the callback.
    """
    _RELOAD_CALLBACKS.append(callback)
    logger.info(f"Registered reload callback: {callback.__qualname__}")


def _check_and_reload() -> bool:
    """
    Check if config file has changed (by mtime). Reload if so.
    Returns True if config was reloaded.
    """
    try:
        config_path = Path(_CONFIG_PATH)
        if not config_path.exists():
            return False

        current_mtime = config_path.stat().st_mtime
        if current_mtime <= _CONFIG_MTIME:
            return False

        # File changed — reload
        logger.info("Config file change detected, reloading...")
        load_config(force=True)

        # Notify all registered callbacks
        for cb in _RELOAD_CALLBACKS:
            try:
                cb()
            except Exception as e:
                logger.error(f"Reload callback {cb.__qualname__} failed: {e}", exc_info=True)

        return True

    except Exception as e:
        logger.error(f"Config reload check failed: {e}", exc_info=True)
        return False


def start_config_watcher(interval_s: float = 5.0) -> threading.Thread | None:
    """
    Start a background daemon thread that polls config file for changes.

    Uses mtime polling (not inotify) because:
    - Works reliably with Docker bind mounts (inotify doesn't always fire)
    - Works across NFS/CIFS mounts
    - 5-second poll is cheap and sufficient for config changes
    - No extra dependencies

    Args:
        interval_s: Seconds between checks (default 5.0).
    Returns:
        The watcher thread (already started), or None if already running.
    """
    global _WATCHER_STARTED
    if _WATCHER_STARTED:
        logger.warning("Config watcher already running, skipping duplicate start")
        return None

    def _watcher_loop():
        logger.info(f"Config watcher started (poll every {interval_s}s): {_CONFIG_PATH}")
        while True:
            time.sleep(interval_s)
            _check_and_reload()

    thread = threading.Thread(target=_watcher_loop, name="config-watcher", daemon=True)
    thread.start()
    _WATCHER_STARTED = True
    return thread


# ============================================================================
# Config Accessors — always read from LATEST config (hot-reload safe)
# ============================================================================

def get_deployment_config(name: str) -> dict:
    """Get config for a specific deployment by name key."""
    cfg = load_config()
    dep = cfg.get("deployments", {}).get(name)
    if dep is None:
        raise KeyError(f"Deployment '{name}' not found in config")
    return dep


def get_autoscaling_config() -> dict:
    """Get autoscaling config with defaults."""
    cfg = load_config()
    defaults = {
        "min_replicas": 1,
        "max_replicas": 4,
        "target_ongoing_requests": 8,
        "upscale_delay_s": 10,
        "downscale_delay_s": 60,
        "smoothing_factor": 0.5,
    }
    result = defaults.copy()
    result.update(cfg.get("autoscaling", {}))
    return result


def get_rate_limit_config() -> dict:
    """Get rate limiting config (always latest — hot-reloadable)."""
    cfg = load_config()
    return cfg.get("rate_limit", {})


def get_tier_config(tier: str) -> dict:
    """Get rate limit config for a specific tier (always latest)."""
    rl = get_rate_limit_config()
    tiers = rl.get("tiers", {})
    default_tier = rl.get("default_tier", "T1")
    return tiers.get(tier, tiers.get(default_tier, {}))


def get_cluster_config() -> dict:
    """Get cluster (head/worker) config."""
    cfg = load_config()
    return cfg.get("cluster", {})


def get_logging_config() -> dict:
    """Get logging config."""
    cfg = load_config()
    return cfg.get("logging", {"level": "INFO", "format": "json"})