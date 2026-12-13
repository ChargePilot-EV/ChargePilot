"""Optional Redis backend for shared login rate limiting and ACN analytics caching."""

import json
import logging
import threading
from typing import Any, Dict, Optional, Tuple

import redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_CLIENT_LOCK = threading.Lock()
_REDIS_CLIENTS: Dict[Tuple[str, float], redis.Redis] = {}


def clear_redis_client_cache() -> None:
    """Clear cached Redis client instances (used in tests)."""
    with _CLIENT_LOCK:
        for client in _REDIS_CLIENTS.values():
            try:
                client.close()
            except Exception:
                pass
        _REDIS_CLIENTS.clear()


def get_redis_client(
    redis_url: Optional[str], timeout_seconds: float = 1.5
) -> Optional[redis.Redis]:
    """Return a cached Redis client if redis_url is configured, else None."""
    cleaned = (redis_url or "").strip()
    if not cleaned:
        return None
    key = (cleaned, float(timeout_seconds))
    with _CLIENT_LOCK:
        if key not in _REDIS_CLIENTS:
            _REDIS_CLIENTS[key] = redis.Redis.from_url(
                cleaned,
                socket_connect_timeout=float(timeout_seconds),
                socket_timeout=float(timeout_seconds),
                decode_responses=True,
            )
        return _REDIS_CLIENTS[key]


def ping_redis(redis_url: Optional[str], timeout_seconds: float = 1.5) -> str:
    """Return 'disabled', 'ok', or 'degraded' without raising."""
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return "disabled"
    try:
        return "ok" if client.ping() else "degraded"
    except (RedisError, OSError, ValueError) as exc:
        logger.warning("Redis readiness check failed: %s", exc)
        return "degraded"


def redis_get_json(
    cache_key: str, redis_url: Optional[str], timeout_seconds: float = 1.5
) -> Optional[Dict[str, Any]]:
    """Fetch a JSON dict from Redis; return None on miss or Redis error."""
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return None
    try:
        raw = client.get(cache_key)
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (RedisError, OSError, ValueError, TypeError) as exc:
        logger.warning("Redis cache read failed (%s); falling back to local cache.", exc)
        return None


def redis_set_json(
    cache_key: str,
    value: Dict[str, Any],
    ttl_seconds: int = 3600,
    redis_url: Optional[str] = None,
    timeout_seconds: float = 1.5,
) -> bool:
    """Store a JSON dict in Redis with TTL; return False on error or when disabled."""
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return False
    try:
        client.set(cache_key, json.dumps(value, ensure_ascii=False), ex=int(ttl_seconds))
        return True
    except (RedisError, OSError, TypeError, ValueError) as exc:
        logger.warning("Redis cache write failed (%s); continuing with local cache.", exc)
        return False


def redis_rate_limit_check(
    ip_address: str,
    username: str,
    max_attempts: int,
    window_seconds: int,
    redis_url: Optional[str],
    timeout_seconds: float = 1.5,
) -> Optional[bool]:
    """
    Check Redis rate-limit counters.
    Returns True/False when Redis succeeds, or None on Redis failure/unconfigured
    so callers safely fall back to in-memory rate limiting.
    """
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return None
    ip_key = ip_address or "unknown"
    user_norm = (username or "").strip().lower()
    user_rk = f"cp:rl:user:{ip_key}:{user_norm}"
    ip_rk = f"cp:rl:ip:{ip_key}"
    max_ip_attempts = max(max_attempts * 3, max_attempts)
    try:
        u_raw, ip_raw = client.mget([user_rk, ip_rk])
        u_cnt = int(u_raw or 0)
        ip_cnt = int(ip_raw or 0)
        return u_cnt >= max_attempts or ip_cnt >= max_ip_attempts
    except (RedisError, OSError, ValueError, TypeError) as exc:
        logger.warning("Redis rate-limit check failed (%s); using in-memory fallback.", exc)
        return None


def redis_rate_limit_record(
    ip_address: str,
    username: str,
    window_seconds: int,
    redis_url: Optional[str],
    timeout_seconds: float = 1.5,
) -> Optional[int]:
    """Increment Redis failed-login counters with TTL; return None on failure/unconfigured."""
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return None
    ip_key = ip_address or "unknown"
    user_norm = (username or "").strip().lower()
    user_rk = f"cp:rl:user:{ip_key}:{user_norm}"
    ip_rk = f"cp:rl:ip:{ip_key}"
    try:
        pipe = client.pipeline()
        pipe.incr(user_rk)
        pipe.ttl(user_rk)
        pipe.incr(ip_rk)
        pipe.ttl(ip_rk)
        res = pipe.execute()
        u_count, u_ttl, _ip_count, ip_ttl = int(res[0]), int(res[1]), int(res[2]), int(res[3])
        if u_count == 1 or u_ttl < 0:
            client.expire(user_rk, int(window_seconds))
        if _ip_count == 1 or ip_ttl < 0:
            client.expire(ip_rk, int(window_seconds))
        return u_count
    except (RedisError, OSError, ValueError, TypeError) as exc:
        logger.warning("Redis rate-limit record failed (%s); using in-memory fallback.", exc)
        return None


def redis_rate_limit_reset(
    ip_address: str,
    username: str,
    redis_url: Optional[str],
    timeout_seconds: float = 1.5,
) -> None:
    """Clear user-specific Redis failed-login counter after successful login."""
    client = get_redis_client(redis_url, timeout_seconds=timeout_seconds)
    if client is None:
        return
    ip_key = ip_address or "unknown"
    user_norm = (username or "").strip().lower()
    user_rk = f"cp:rl:user:{ip_key}:{user_norm}"
    try:
        client.delete(user_rk)
    except (RedisError, OSError) as exc:
        logger.warning("Redis rate-limit reset failed (%s).", exc)
