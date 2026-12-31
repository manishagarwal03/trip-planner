import base64
import hashlib
import re
from types import SimpleNamespace

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from trip_planner.models.conversation import ConversationState
from trip_planner.ui.hosted import HostedConfig, create_hosted_app
from trip_planner.ui.hosted_store import SessionStore, Busy, StoreError, SAVE, RESET, RELEASE, RESERVE, TTL

ORIGIN = "https://planner.example"


class FakeRedis:
    """Emulate Redis commands locally, not a provider integration test."""
    def __init__(self):
        self.data = {}
        self.fail = False
    def call(self, cmd, *args):
        if self.fail:
            raise StoreError()
        if cmd == "GET":
            return self.data.get(args[0])
        if cmd == "SET":
            key, val, _, _, _ = args
            if key in self.data:
                return None
            self.data[key] = val
            return "OK"
        script, count, *rest = args
        keys, vals = rest[:count], rest[count:]
        if script == RESERVE:
            n = self.data.get(keys[0], 0)
            if n >= vals[0]:
                return 0
            self.data[keys[0]] = n + 1
            return 1
        if self.data.get(keys[0]) != vals[0]:
            return 0
        if script == RELEASE:
            del self.data[keys[0]]
        elif script == RESET:
            self.data.pop(keys[1], None)
        elif script == SAVE:
            assert vals[2] == TTL
            self.data[keys[1]] = vals[1]
        else:
            raise AssertionError("Unexpected script")
        return 1


class FakeChat:
    def __init__(self):
        self.state = ConversationState()
        self.direct_lookups = SimpleNamespace(metrics=lambda: {"maps_limit": 0, "flight_limit": 0})
    def ask(self, message):
        if message == "fail":
            self.state.context.origin = "not committed"
            raise RuntimeError("secret provider detail")
        self.state.context.origin = message
        return SimpleNamespace(reply=message, actions=[], sources=[], metrics=[], routing={})


def fixture(limit=10):
    redis = FakeRedis()
    key = Fernet.generate_key()
    store = SessionStore(redis, key, limit)
    cfg = HostedConfig(ORIGIN, {u: hashlib.sha256(p.encode()).hexdigest()
                               for u, p in [("a", "one"), ("b", "two")]}, key, store)
    return redis, store, cfg


def client(cfg, user="a", password="one"):
    c = TestClient(create_hosted_app(cfg, FakeChat), base_url=ORIGIN, headers={"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()})
    r = c.get("/")
    assert r.status_code == 200
    assert "HttpOnly" in r.headers["set-cookie"] and "Secure" in r.headers["set-cookie"]
    csrf = re.search(r'name="trip-session" content="([a-f0-9]+)"', r.text).group(1)
    c.headers.update({"X-Trip-Session": csrf, "Origin": ORIGIN})
    return c


def test_invited_sessions_are_isolated_and_resumed_across_instances():
    redis, store, cfg = fixture()
    a, b = client(cfg), client(cfg, "b", "two")
    assert a.post("/api/chat", json={"message": "Dubai"}).status_code == 200
    assert "origin" not in b.get("/api/state").json()["context"]
    assert all("Dubai" not in str(v) for v in redis.data.values())
    resumed = TestClient(create_hosted_app(cfg, FakeChat), base_url=ORIGIN,
                         cookies=a.cookies, headers=dict(a.headers))
    assert resumed.get("/api/state").json()["context"]["origin"] == "Dubai"
    failed = resumed.post("/api/chat", json={"message": "fail"})
    assert failed.status_code == 502 and "secret" not in failed.text
    assert resumed.get("/api/state").json()["context"]["origin"] == "Dubai"
    assert resumed.post("/api/reset", json={}).status_code == 200
    assert "origin" not in a.get("/api/state").json()["context"]


def test_auth_origin_csrf_and_limit():
    _, _, cfg = fixture(1)
    c = TestClient(create_hosted_app(cfg, FakeChat), base_url=ORIGIN)
    assert c.get("/").status_code == 401
    assert c.get("/app.js").status_code == 401
    assert c.get("/api/state", auth=("a","wrong")).status_code == 401
    assert c.get("/", headers={"Host": "hostile.example"}).status_code == 403
    a, b = client(cfg), client(cfg, "b", "two")
    assert a.post("/api/chat", headers={"Origin": "https://evil.example"}, json={"message": "Dubai"}).status_code == 403
    assert a.post("/api/chat", headers={"X-Trip-Session": "wrong"}, json={"message": "Dubai"}).status_code == 403
    assert a.post("/api/chat", headers={"Origin": ""}, json={"message": "Dubai"}).status_code == 403
    assert a.post("/api/chat", json={"message": "/lookup-help"}).status_code == 400
    assert a.post("/api/chat", json={"message": "Dubai"}).status_code == 200
    assert a.post("/api/reset", json={}).status_code == 200
    assert b.post("/api/chat", json={"message": "Georgia"}).status_code == 429


def test_lease_and_encryption_binding():
    redis, store, _ = fixture()
    lease = store.acquire("s")
    try:
        store.acquire("s")
        assert False
    except Busy:
        pass
    store.save("s", lease, {"a": 1})
    assert store.load("s") == {"a": 1}
    redis.data["trip-beta:v1:other:state"] = redis.data["trip-beta:v1:s:state"]
    try:
        store.load("other")
        assert False
    except StoreError:
        pass
    store.release("s", lease)
    new = store.acquire("s")
    try:
        store.save("s", lease, {"a": 2})
        assert False
    except StoreError:
        pass
    store.release("s", lease)
    store.save("s", new, {"a": 3})
    assert store.load("s") == {"a": 3}


def test_store_failure_does_not_expose_exception_or_run_turn():
    redis, _, cfg = fixture()
    a = client(cfg)
    redis.fail = True
    assert a.get("/api/state").status_code == 503
    assert a.post("/api/chat", json={"message": "Dubai"}).status_code == 503


def test_missing_config_fails_closed(monkeypatch):
    monkeypatch.delenv("TRIP_SESSION_RETENTION_CONFIRMED", raising=False)
    c = TestClient(create_hosted_app(chat_factory=FakeChat), base_url=ORIGIN)
    assert c.get("/").status_code == 503