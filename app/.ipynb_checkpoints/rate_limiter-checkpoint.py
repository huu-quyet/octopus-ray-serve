"""
Octopus Rate Limiter
Global rate limiting + per-user tier-based limits.
In-memory sliding window — no Redis dependency.
Thread-safe via asyncio locks.

User secret format: "T{tier}_{secret}" e.g. "T1_abcd12345", "T2_xyz789"
"""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from app.config_loader import get_rate_limit_config, get_tier_config
from app.logging_setup import get_logger

logger = get_logger("rate_limiter")


@dataclass
class SlidingWindow:
    """Sliding window counter for rate limiting."""
    timestamps: list[float] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def count_in_window(self, window_seconds: float) -> int:
        """Count requests within the sliding window."""
        now = time.monotonic()
        cutoff = now - window_seconds
        async with self.lock:
            # Prune old entries
            self.timestamps = [t for t in self.timestamps if t > cutoff]
            return len(self.timestamps)

    async def add(self) -> None:
        """Record a new request."""
        async with self.lock:
            self.timestamps.append(time.monotonic())


@dataclass
class ConcurrencyTracker:
    """Track concurrent in-flight requests per user."""
    count: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def acquire(self, limit: int) -> bool:
        """Try to acquire a concurrency slot. Returns False if at limit."""
        if limit == -1:
            async with self.lock:
                self.count += 1
            return True
        async with self.lock:
            if self.count >= limit:
                return False
            self.count += 1
            return True

    async def release(self) -> None:
        """Release a concurrency slot."""
        async with self.lock:
            self.count = max(0, self.count - 1)


class RateLimiter:
    """
    Production rate limiter with:
    - Global requests/second limit
    - Per-user tier-based limits (per-minute, per-hour, concurrent)
    - Automatic tier extraction from user secret
    - Hot-reload: config changes take effect on next request (no restart)
    """

    def __init__(self) -> None:
        self._config = get_rate_limit_config()
        self._global_window = SlidingWindow()
        self._user_minute_windows: dict[str, SlidingWindow] = defaultdict(SlidingWindow)
        self._user_hour_windows: dict[str, SlidingWindow] = defaultdict(SlidingWindow)
        self._user_concurrency: dict[str, ConcurrencyTracker] = defaultdict(ConcurrencyTracker)

        # Register for config hot-reload notifications
        from app.config_loader import register_reload_callback
        register_reload_callback(self._on_config_reload)

        logger.info("Rate limiter initialized",
                     extra={"global_rps": self._config.get("global", {}).get("requests_per_second", 500)})

    def _on_config_reload(self) -> None:
        """
        Called by config watcher when config.yaml changes.
        Refreshes rate limit config reference.
        Note: sliding windows are NOT reset — only limits change.
        This means existing users keep their request history
        but are evaluated against the NEW limits.
        """
        old_config = self._config
        self._config = get_rate_limit_config()
        logger.info(
            "Rate limiter config hot-reloaded",
            extra={
                "old_global_rps": old_config.get("global", {}).get("requests_per_second"),
                "new_global_rps": self._config.get("global", {}).get("requests_per_second"),
            }
        )

    @staticmethod
    def extract_tier(secret: str | None) -> str:
        """
        Extract tier from user secret.
        Format: "T{N}_{rest}" → tier = "T{N}"
        Falls back to default tier if invalid.
        """
        if not secret:
            return get_rate_limit_config().get("default_tier", "T1")
        # Parse "T1_abcd..." → "T1"
        parts = secret.split("_", 1)
        if len(parts) >= 1 and parts[0].startswith("T") and parts[0][1:].isdigit():
            tier = parts[0]
            # Validate tier exists in config
            tiers = get_rate_limit_config().get("tiers", {})
            if tier in tiers:
                return tier
        return get_rate_limit_config().get("default_tier", "T1")

    async def check_global(self) -> bool:
        """Check global rate limit. Returns True if allowed."""
        global_cfg = self._config.get("global", {})
        rps = global_cfg.get("requests_per_second", 500)
        burst = global_cfg.get("burst", 1000)

        count = await self._global_window.count_in_window(1.0)
        if count >= burst:
            logger.warning("Global rate limit hit", extra={"current": count, "limit": burst})
            return False
        return True

    async def check_user(self, secret: str | None) -> tuple[bool, str, dict]:
        """
        Check per-user tier rate limit.
        Returns: (allowed, tier, info_dict)
        """
        tier = self.extract_tier(secret)
        tier_cfg = get_tier_config(tier)
        user_key = secret or "__anonymous__"

        info = {"tier": tier, "user_key": user_key[:8] + "..."}

        # Check per-minute limit
        rpm = tier_cfg.get("requests_per_minute", 30)
        if rpm != -1:
            minute_count = await self._user_minute_windows[user_key].count_in_window(60.0)
            if minute_count >= rpm:
                info["reason"] = "per_minute_exceeded"
                info["limit"] = rpm
                info["current"] = minute_count
                return False, tier, info

        # Check per-hour limit
        rph = tier_cfg.get("requests_per_hour", 500)
        if rph != -1:
            hour_count = await self._user_hour_windows[user_key].count_in_window(3600.0)
            if hour_count >= rph:
                info["reason"] = "per_hour_exceeded"
                info["limit"] = rph
                info["current"] = hour_count
                return False, tier, info

        # Check concurrent requests
        max_conc = tier_cfg.get("concurrent_requests", 4)
        acquired = await self._user_concurrency[user_key].acquire(max_conc)
        if not acquired:
            info["reason"] = "concurrent_exceeded"
            info["limit"] = max_conc
            return False, tier, info

        # Record the request
        await self._user_minute_windows[user_key].add()
        await self._user_hour_windows[user_key].add()
        await self._global_window.add()

        return True, tier, info

    async def release_concurrency(self, secret: str | None) -> None:
        """Release concurrency slot after request completes."""
        user_key = secret or "__anonymous__"
        await self._user_concurrency[user_key].release()

    async def cleanup_stale(self, max_age_hours: int = 2) -> int:
        """Periodic cleanup of stale user entries. Call from background task."""
        cutoff = time.monotonic() - (max_age_hours * 3600)
        removed = 0
        for store in (self._user_minute_windows, self._user_hour_windows):
            stale_keys = []
            for key, window in store.items():
                async with window.lock:
                    if not window.timestamps or window.timestamps[-1] < cutoff:
                        stale_keys.append(key)
            for key in stale_keys:
                del store[key]
                removed += 1
        if removed:
            logger.info(f"Cleaned up {removed} stale rate limit entries")
        return removed