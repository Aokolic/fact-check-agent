"""Async Redis cache with graceful in-memory TTL fallback and hit/miss metrics."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

import redis.asyncio as aioredis

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class CacheService:
    """Stores retrieval results and fact-check artifacts in Redis (fallback: in-memory TTL)."""

    def __init__(self, redis_url: str | None = None, ttl_seconds: int | None = None) -> None:
        cfg = get_settings()
        self.redis_url = redis_url or cfg.redis_url
        self.ttl_seconds = ttl_seconds or cfg.redis_cache_ttl_seconds
        self._redis: aioredis.Redis | None = None
        self._backend: str = "uninitialized"
        self._mem: dict[str, tuple[float, str]] = {}
        self.hits: int = 0
        self.misses: int = 0

    async def connect(self) -> str:
        if self._backend != "uninitialized":
            return self._backend
        try:
            client = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            await client.ping()
            self._redis = client
            self._backend = "redis"
            logger.info("Connected to Redis cache at %s", self.redis_url)
        except Exception as exc:
            self._redis = None
            self._backend = "memory-fallback"
            logger.warning("Redis unavailable (%s); falling back to in-memory TTL cache.", exc)
        return self._backend

    @property
    def backend(self) -> str:
        return self._backend

    @staticmethod
    def make_key(namespace: str, payload: Any) -> str:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"fca:{namespace}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        await self.connect()
        if self._redis is not None:
            try:
                val = await self._redis.get(key)
                if val is not None:
                    self.hits += 1
                    return json.loads(val)
                self.misses += 1
                return None
            except Exception as exc:
                logger.warning("Redis GET error (%s), falling back to miss.", exc)
                self.misses += 1
                return None

        entry = self._mem.get(key)
        if entry is not None:
            exp, val = entry
            if time.time() < exp:
                self.hits += 1
                return json.loads(val)
            self._mem.pop(key, None)
        self.misses += 1
        return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        await self.connect()
        ttl = ttl_seconds or self.ttl_seconds
        serialized = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                await self._redis.set(key, serialized, ex=ttl)
                return
            except Exception as exc:
                logger.warning("Redis SET error (%s), storing in memory fallback.", exc)
        self._mem[key] = (time.time() + ttl, serialized)

    async def clear_namespace(self, namespace: str) -> int:
        await self.connect()
        prefix = f"fca:{namespace}:"
        if self._redis is not None:
            keys = [k async for k in self._redis.scan_iter(match=f"{prefix}*")]
            if keys:
                return int(await self._redis.delete(*keys))
            return 0
        removed = [k for k in self._mem if k.startswith(prefix)]
        for k in removed:
            self._mem.pop(k, None)
        return len(removed)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "backend": self._backend,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._backend = "uninitialized"
