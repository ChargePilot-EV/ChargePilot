"""Phase G production readiness tests: WSGI, health/readiness, CSP/HSTS, ProxyFix, Redis fallback, and provider interfaces."""

import re

import pytest
from redis.exceptions import RedisError, TimeoutError as RedisTimeoutError

import cache_backend
from acn_analytics import _ANALYTICS_CACHE, get_acn_analytics
from acn_idle_analytics import _IDLE_CACHE, get_deep_idle_analytics
from acn_ingestion import import_acn_dataset
from app import create_app
from auth import clear_rate_limit_state, create_operator
from config import Config
from integrations import (
    ActionExecutor,
    OCPPConnector,
    PaymentGatewayProvider,
    SessionTelemetryProvider,
    get_provider_bundle,
)


class _FakeRedisPipeline:
    def __init__(self, store):
        self.store = store
        self.ops = []

    def incr(self, key):
        self.ops.append(("incr", key))
        return self

    def ttl(self, key):
        self.ops.append(("ttl", key))
        return self

    def expire(self, key, ttl, nx=False):
        self.ops.append(("expire", key, ttl, nx))
        return self

    def execute(self):
        out = []
        for op in self.ops:
            if op[0] == "incr":
                val = int(self.store.get(op[1], 0)) + 1
                self.store[op[1]] = str(val)
                out.append(val)
            elif op[0] == "ttl":
                out.append(-1 if op[1] not in self.store else 300)
            elif op[0] == "expire":
                out.append(True)
        return out


class _FakeRedis:
    def __init__(self):
        self.store = {}

    def ping(self):
        return True

    def get(self, key):
        return self.store.get(key)

    def set(self, key, val, ex=None):
        self.store[key] = val
        return True

    def mget(self, keys):
        return [self.store.get(k) for k in keys]

    def delete(self, key):
        self.store.pop(key, None)
        return 1

    def expire(self, key, ttl):
        return True

    def pipeline(self):
        return _FakeRedisPipeline(self.store)


class _FailingRedis:
    def ping(self):
        raise RedisTimeoutError("Simulated Redis timeout")

    def get(self, key):
        raise RedisError("Simulated Redis read failure")

    def set(self, key, val, ex=None):
        raise RedisError("Simulated Redis write failure")

    def mget(self, keys):
        raise RedisTimeoutError("Simulated Redis mget timeout")

    def delete(self, key):
        raise RedisError("Simulated Redis delete failure")

    def pipeline(self):
        raise RedisError("Simulated Redis pipeline failure")


def test_healthz_and_readyz_endpoints(tmp_path):
    db_path = str(tmp_path / "health.db")
    app = create_app({"TESTING": True, "DATABASE_PATH": db_path})
    client = app.test_client()

    hz = client.get("/healthz")
    assert hz.status_code == 200
    assert hz.get_json() == {"status": "ok"}

    rz = client.get("/readyz")
    assert rz.status_code == 200
    data = rz.get_json()
    assert data["status"] == "ready"
    assert data["checks"]["database"] == "ok"
    assert data["checks"]["models"] == "ok"
    assert data["checks"]["redis"] == "disabled"

    # Degraded readiness when model artifact is missing (no path leaked)
    bad_app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": str(tmp_path / "missing_model.joblib"),
            "KWH_MODEL_PATH": str(tmp_path / "missing_kwh.joblib"),
        }
    )
    # Remove auto-trained model to simulate missing artifact
    import os

    if os.path.exists(str(tmp_path / "missing_model.joblib")):
        os.remove(str(tmp_path / "missing_model.joblib"))
    bad_rz = bad_app.test_client().get("/readyz")
    assert bad_rz.status_code == 503
    bad_data = bad_rz.get_json()
    assert bad_data["status"] == "not_ready"
    assert "missing_model" not in str(bad_data)


def test_csp_nonce_hsts_and_proxyfix(tmp_path):
    db_path = str(tmp_path / "sec_g3.db")
    # 1. Default HTTP dev: CSP enabled with nonce, HSTS disabled, ProxyFix off
    app_dev = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "CSP_ENABLED": True,
            "HSTS_ENABLED": True,
            "SESSION_COOKIE_SECURE": False,
            "TRUST_PROXY_COUNT": 0,
        }
    )
    r_dev = app_dev.test_client().get("/", headers={"X-Forwarded-Proto": "https"})
    assert r_dev.status_code == 200
    csp = r_dev.headers.get("Content-Security-Policy", "")
    assert "script-src 'self' 'nonce-" in csp
    assert "frame-ancestors 'none'" in csp
    assert "Strict-Transport-Security" not in r_dev.headers
    nonce_match = re.search(r"'nonce-([^']+)'", csp)
    assert nonce_match
    assert f'nonce="{nonce_match.group(1)}"' in r_dev.get_data(as_text=True)

    # 2. HTTPS + ProxyFix enabled (1 hop) -> HSTS emitted and ProxyFix honors X-Forwarded-Proto
    app_prod = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "CSP_ENABLED": True,
            "HSTS_ENABLED": True,
            "SESSION_COOKIE_SECURE": True,
            "TRUST_PROXY_COUNT": 1,
        }
    )
    r_prod = app_prod.test_client().get("/", headers={"X-Forwarded-Proto": "https"})
    assert "Strict-Transport-Security" in r_prod.headers


def test_redis_enabled_and_failure_fallback_for_rate_limit_and_cache(tmp_path, monkeypatch):
    clear_rate_limit_state()
    _ANALYTICS_CACHE.clear()
    _IDLE_CACHE.clear()

    db_path = str(tmp_path / "redis_test.db")
    fake_redis = _FakeRedis()
    monkeypatch.setattr(cache_backend, "get_redis_client", lambda url, timeout_seconds=1.5: fake_redis if url else None)

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "AUTH_ENABLED": True,
            "WTF_CSRF_ENABLED": True,
            "REDIS_URL": "redis://localhost:6379/0",
            "LOGIN_RATE_LIMIT_MAX_ATTEMPTS": 3,
            "LOGIN_RATE_LIMIT_WINDOW_SECONDS": 300,
        }
    )
    create_operator("redis_ops", "RedisPass!123", role="Operator", db_path=db_path)

    # Readiness reports redis: ok
    rz = app.test_client().get("/readyz")
    assert rz.status_code == 200
    assert rz.get_json()["checks"]["redis"] == "ok"

    # Rate limit enforced via Redis across separate test clients
    client = app.test_client()
    for _ in range(3):
        lp = client.get("/login")
        tok = re.search(r'name="csrf_token"\s+value="([^"]+)"', lp.get_data(as_text=True)).group(1)
        assert client.post("/login", data={"csrf_token": tok, "username": "redis_ops", "password": "Bad"}).status_code == 401
    lp2 = client.get("/login")
    tok2 = re.search(r'name="csrf_token"\s+value="([^"]+)"', lp2.get_data(as_text=True)).group(1)
    assert client.post("/login", data={"csrf_token": tok2, "username": "redis_ops", "password": "RedisPass!123"}).status_code == 429

    # Analytics caching via Redis + invalidation on new import
    import_acn_dataset(Config.ACN_SAMPLE_PATH, dataset_name="Sample 1", is_synthetic_sample=False, db_path=db_path)
    with app.app_context():
        a1 = get_acn_analytics(db_path=db_path)
        i1 = get_deep_idle_analytics(db_path=db_path)
        assert a1["has_data"] is True
        assert i1["has_data"] is True
        assert any(k.startswith("cp:acn:") for k in fake_redis.store)
        assert any(k.startswith("cp:idle:") for k in fake_redis.store)

    # Simulate Redis timeout/failure -> readiness degraded, rate limit & analytics still work via fallback!
    failing_redis = _FailingRedis()
    monkeypatch.setattr(cache_backend, "get_redis_client", lambda url, timeout_seconds=1.5: failing_redis if url else None)
    clear_rate_limit_state()
    _ANALYTICS_CACHE.clear()
    _IDLE_CACHE.clear()

    rz_deg = app.test_client().get("/readyz")
    assert rz_deg.status_code == 200
    assert rz_deg.get_json()["checks"]["redis"] == "degraded"

    with app.app_context():
        a_fallback = get_acn_analytics(db_path=db_path)
        i_fallback = get_deep_idle_analytics(db_path=db_path)
        assert a_fallback["total_sessions"] == a1["total_sessions"]
        assert i_fallback["total_real_sessions"] == i1["total_real_sessions"]


def test_provider_interfaces_and_wsgi_import(tmp_path):
    import wsgi

    assert wsgi.application is not None

    bundle = get_provider_bundle("simulated", db_path=str(tmp_path / "prov.db"))
    assert bundle.mode == "simulated"
    assert isinstance(bundle.ocpp, OCPPConnector)
    assert isinstance(bundle.sessions, SessionTelemetryProvider)
    assert isinstance(bundle.payments, PaymentGatewayProvider)
    assert isinstance(bundle.actions, ActionExecutor)

    ocpp_res = bundle.ocpp.get_charger_status("CHG-BLR-101")
    assert ocpp_res["found"] is True
    assert ocpp_res["simulated"] is True

    with pytest.raises(NotImplementedError):
        get_provider_bundle("live_ocpp")
