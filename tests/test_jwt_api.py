import pytest

from app import create_app
from auth import clear_rate_limit_state, create_operator, set_operator_active


@pytest.fixture()
def env(tmp_path):
    clear_rate_limit_state()
    db = str(tmp_path / "t.db")
    app = create_app({"TESTING": True, "DATABASE_PATH": db, "AUTH_ENABLED": True,
                      "WTF_CSRF_ENABLED": True, "JWT_SECRET_KEY": "k" * 40})
    user = create_operator("viewer1", "password123", role="Viewer", db_path=db)
    return app, app.test_client(), db, user


def login(client, password="password123"):
    return client.post("/api/v1/auth/token", json={"username": "viewer1", "password": password})


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_token_grants_access(env):
    _, client, _, _ = env
    tokens = login(client).get_json()
    res = client.get("/api/v1/me", headers=bearer(tokens["access_token"]))
    assert res.get_json()["role"] == "Viewer"


def test_rejects_bad_credentials_and_tokens(env):
    _, client, _, _ = env
    assert login(client, "wrong-password").status_code == 401
    assert client.get("/api/v1/tickets").status_code == 401
    assert client.get("/api/v1/tickets", headers=bearer("junk")).status_code == 401
    refresh = login(client).get_json()["refresh_token"]
    assert client.get("/api/v1/tickets", headers=bearer(refresh)).status_code == 401


def test_refresh_rotates_and_reuse_revokes_all(env):
    _, client, _, _ = env
    old = login(client).get_json()["refresh_token"]
    new = client.post("/api/v1/auth/refresh", json={"refresh_token": old}).get_json()
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": old}).status_code == 401
    res = client.post("/api/v1/auth/refresh", json={"refresh_token": new["refresh_token"]})
    assert res.status_code == 401


def test_logout_and_deactivation(env):
    _, client, db, user = env
    tokens = login(client).get_json()
    client.post("/api/v1/auth/logout", json={"refresh_token": tokens["refresh_token"]})
    res = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert res.status_code == 401
    set_operator_active(user["id"], False, db_path=db)
    assert client.get("/api/v1/me", headers=bearer(tokens["access_token"])).status_code == 401


def test_disabled_without_secret(env):
    app, client, _, _ = env
    app.config["JWT_SECRET_KEY"] = ""
    assert login(client).status_code == 503
