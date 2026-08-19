"""Rate limiter for cloud API methods.

Token-bucket implementation per provider with exponential backoff + jitter
on 429 / rate-limit errors. Reads provider limits from config/rate_limits.yaml.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger("experiments.rate_limiter")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "rate_limits.yaml"


def _load_config(path: Path | None = None) -> dict[str, Any]:
    """Load rate limit config from YAML."""
    path = path or _DEFAULT_CONFIG_PATH
    if not path.exists():
        logger.warning("Rate limit config not found at %s, using permissive defaults", path)
        return {"providers": {}}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"providers": {}}


class RateLimiter:
    """Per-provider rate limiter using asyncio.Semaphore and simple time-based throttling.

    Usage::

        limiter = RateLimiter("inception")
        async with limiter.acquire():
            result = await call_api(...)
    """

    def __init__(
        self,
        provider: str,
        config_path: Path | None = None,
        max_retries: int = 5,
    ) -> None:
        self.provider = provider
        self._max_retries = max_retries

        config = _load_config(config_path)
        provider_cfg = config.get("providers", {}).get(provider, {})

        self._rpm = provider_cfg.get("rpm", 60)
        self._tpm = provider_cfg.get("tpm", 100_000)
        self._max_concurrent = provider_cfg.get("max_concurrent", 3)

        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._min_interval = 60.0 / self._rpm if self._rpm > 0 else 0.0
        self._last_call_time: float = 0.0
        self._lock = asyncio.Lock()

        logger.info(
            "RateLimiter(%s): rpm=%d, tpm=%d, max_concurrent=%d",
            provider, self._rpm, self._tpm, self._max_concurrent,
        )

    async def acquire(self) -> _RateLimitContext:
        """Return an async context manager that enforces rate limits."""
        return _RateLimitContext(self)

    async def _wait_for_slot(self) -> None:
        """Wait until we can make another request without exceeding RPM."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_time
            if elapsed < self._min_interval:
                wait_time = self._min_interval - elapsed
                logger.debug("Rate limiter %s: sleeping %.2fs", self.provider, wait_time)
                await asyncio.sleep(wait_time)
            self._last_call_time = time.monotonic()

    def backoff_delay(self, attempt: int) -> float:
        """Compute exponential backoff with jitter for a given attempt number."""
        base_delay = min(2 ** attempt, 60)  # cap at 60s
        jitter = random.uniform(0, base_delay * 0.5)
        return base_delay + jitter


class _RateLimitContext:
    """Async context manager for rate-limited API calls."""

    def __init__(self, limiter: RateLimiter) -> None:
        self._limiter = limiter

    async def __aenter__(self) -> RateLimiter:
        await self._limiter._semaphore.acquire()
        await self._limiter._wait_for_slot()
        return self._limiter

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._limiter._semaphore.release()


async def rate_limited_call(
    limiter: RateLimiter,
    coro_factory: Any,
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, int]:
    """Execute an async callable with rate limiting and retries.

    Returns (result, retry_count). Raises the last exception if all retries fail.
    """
    last_exc: BaseException | None = None
    for attempt in range(limiter._max_retries):
        try:
            ctx = await limiter.acquire()
            async with ctx:
                result = await coro_factory(*args, **kwargs)
                return result, attempt
        except Exception as exc:
            last_exc = exc
            err_str = str(exc).lower()
            is_rate_limit = (
                "429" in err_str
                or "rate" in err_str
                or "quota" in err_str
                or "too many" in err_str
            )
            if is_rate_limit and attempt < limiter._max_retries - 1:
                delay = limiter.backoff_delay(attempt)
                logger.warning(
                    "Rate limit hit for %s (attempt %d/%d), backing off %.1fs: %s",
                    limiter.provider, attempt + 1, limiter._max_retries, delay, exc,
                )
                await asyncio.sleep(delay)
            elif attempt < limiter._max_retries - 1:
                delay = limiter.backoff_delay(attempt)
                logger.warning(
                    "Error for %s (attempt %d/%d), retrying in %.1fs: %s",
                    limiter.provider, attempt + 1, limiter._max_retries, delay, exc,
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "All %d retries exhausted for %s: %s",
                    limiter._max_retries, limiter.provider, exc,
                )

    assert last_exc is not None
    raise last_exc
