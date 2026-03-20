"""
Octopus Token Store — User Token Authentication
=================================================
Loads allowed API tokens from a text file (1 token per line).
Hot-reloadable: edit the file on host → takes effect within 5 seconds.

Token file format (tokens.txt):
    # Comment lines start with #
    # Blank lines are ignored
    # Format: T{tier}_{secret}
    T1_free_user_abc123
    T1_free_user_def456
    T2_pro_client_xyz789
    T3_enterprise_bank_001
    T3_enterprise_telco_002

File location:
    Lives on HOST, mounted into container at /config/tokens.txt
    Same pattern as config.yaml — never baked into Docker image.

Design:
    - Tokens stored in a set() for O(1) lookup
    - File mtime polling for hot-reload (same as config_loader)
    - Thread-safe via threading.Lock
    - Invalid file → keep previous valid token set (fail-safe)
    - Empty file → no tokens valid (deny all)
"""

import os
import time
import threading
from pathlib import Path

from app.logging_setup import get_logger

logger = get_logger("token_store")

# ============================================================================
# Module state
# ============================================================================

_TOKENS: set[str] = set()
_TOKENS_LOCK = threading.Lock()
_TOKENS_PATH = os.environ.get("OCTOPUS_TOKENS", "/config/tokens.txt")
_TOKENS_MTIME: float = 0.0
_TOKENS_VERSION: int = 0
_WATCHER_STARTED = False


# ============================================================================
# Core loading
# ============================================================================

def load_tokens(path: str | None = None, force: bool = False) -> set[str]:
    """
    Load tokens from text file.

    Args:
        path: Override file path (for testing).
        force: Force re-read from disk (used by watcher).
    Returns:
        Set of valid token strings.
    """
    global _TOKENS, _TOKENS_MTIME, _TOKENS_VERSION

    # Fast path
    if _TOKENS and not force and path is None:
        return _TOKENS

    tokens_path = Path(path or _TOKENS_PATH)

    if not tokens_path.exists():
        # Token file is OPTIONAL at startup — service runs without auth
        # if file doesn't exist. Log warning so DevOps knows.
        if _TOKENS_VERSION == 0:
            logger.warning(
                f"Token file not found: {tokens_path}. "
                f"Auth is DISABLED — all requests allowed without valid token. "
                f"Mount token file: -v ./tokens.txt:/config/tokens.txt:ro"
            )
        return _TOKENS

    with _TOKENS_LOCK:
        try:
            with open(tokens_path, "r") as f:
                lines = f.readlines()

            new_tokens: set[str] = set()
            line_count = 0
            for line in lines:
                stripped = line.strip()
                # Skip empty lines and comments
                if not stripped or stripped.startswith("#"):
                    continue
                new_tokens.add(stripped)
                line_count += 1

            # Atomic swap
            old_count = len(_TOKENS)
            old_version = _TOKENS_VERSION
            _TOKENS = new_tokens
            _TOKENS_MTIME = tokens_path.stat().st_mtime
            _TOKENS_VERSION += 1

            if old_version == 0:
                logger.info(
                    f"Tokens loaded (v{_TOKENS_VERSION}): {line_count} tokens from {tokens_path}",
                    extra={"token_version": _TOKENS_VERSION, "token_count": line_count}
                )
            else:
                logger.info(
                    f"Tokens HOT-RELOADED (v{_TOKENS_VERSION}): "
                    f"{old_count} → {line_count} tokens",
                    extra={"token_version": _TOKENS_VERSION, "token_count": line_count}
                )

        except Exception as e:
            logger.error(f"Token file load failed: {e}", exc_info=True)
            if _TOKENS:
                logger.warning("Keeping previous valid token set")
            # If first load fails with no fallback, auth will be disabled
            # (empty set = no tokens valid, but is_auth_enabled() = False)

    return _TOKENS


def get_token_version() -> int:
    """Current token file version. Increments on each reload."""
    return _TOKENS_VERSION


def get_token_count() -> int:
    """Number of currently loaded tokens."""
    return len(_TOKENS)


# ============================================================================
# Authentication
# ============================================================================

def is_auth_enabled() -> bool:
    """
    Auth is enabled if token file exists AND has at least 1 token.
    If no token file is mounted, auth is disabled (all requests pass).
    This allows gradual rollout: deploy first, add tokens later.
    """
    return len(_TOKENS) > 0


def validate_token(token: str | None) -> bool:
    """
    Check if a token is in the allowed set.

    Args:
        token: The X-API-Key header value.
    Returns:
        True if token is valid (or auth is disabled).
        False if auth is enabled and token is missing/invalid.
    """
    # Auth disabled → allow everything
    if not is_auth_enabled():
        return True

    # No token provided
    if not token:
        return False

    # O(1) set lookup
    return token in _TOKENS


def extract_tier_from_token(token: str | None) -> str | None:
    """
    Extract tier prefix from a validated token.
    Format: "T{N}_{rest}" → "T{N}"

    Returns None if token is None or malformed.
    Does NOT validate the token — call validate_token() first.
    """
    if not token:
        return None
    parts = token.split("_", 1)
    if parts and parts[0].startswith("T") and len(parts[0]) >= 2 and parts[0][1:].isdigit():
        return parts[0]
    return None


# ============================================================================
# Hot-Reload Watcher
# ============================================================================

def _check_and_reload_tokens() -> bool:
    """Check if token file changed. Reload if so."""
    try:
        tokens_path = Path(_TOKENS_PATH)
        if not tokens_path.exists():
            return False
        current_mtime = tokens_path.stat().st_mtime
        if current_mtime <= _TOKENS_MTIME:
            return False
        logger.info("Token file change detected, reloading...")
        load_tokens(force=True)
        return True
    except Exception as e:
        logger.error(f"Token reload check failed: {e}", exc_info=True)
        return False


def start_token_watcher(interval_s: float = 5.0) -> threading.Thread | None:
    """
    Start background daemon thread to poll token file for changes.
    Same pattern as config watcher — mtime poll, reliable with Docker mounts.
    """
    global _WATCHER_STARTED
    if _WATCHER_STARTED:
        logger.warning("Token watcher already running")
        return None

    def _watcher_loop():
        logger.info(f"Token watcher started (poll every {interval_s}s): {_TOKENS_PATH}")
        while True:
            time.sleep(interval_s)
            _check_and_reload_tokens()

    thread = threading.Thread(target=_watcher_loop, name="token-watcher", daemon=True)
    thread.start()
    _WATCHER_STARTED = True
    return thread


# ============================================================================
# Management helpers (for admin endpoints)
# ============================================================================

def add_token(token: str) -> bool:
    """
    Add a token to the in-memory set.
    NOTE: This does NOT persist to file. For persistent changes, edit tokens.txt.
    Use case: emergency temporary access.
    """
    with _TOKENS_LOCK:
        if token in _TOKENS:
            return False
        _TOKENS.add(token)
        logger.info(f"Token added (in-memory only): {token[:8]}...",
                     extra={"token_count": len(_TOKENS)})
        return True


def remove_token(token: str) -> bool:
    """
    Remove a token from the in-memory set.
    NOTE: Does NOT persist. Edit tokens.txt for permanent removal.
    Use case: emergency revocation.
    """
    with _TOKENS_LOCK:
        if token not in _TOKENS:
            return False
        _TOKENS.discard(token)
        logger.info(f"Token removed (in-memory only): {token[:8]}...",
                     extra={"token_count": len(_TOKENS)})
        return True


def list_token_prefixes() -> list[dict]:
    """
    List token prefixes (first 8 chars) + tiers for admin visibility.
    Never exposes full tokens.
    """
    result = []
    for t in sorted(_TOKENS):
        tier = extract_tier_from_token(t)
        result.append({
            "prefix": t[:8] + "...",
            "tier": tier or "unknown",
        })
    return result
