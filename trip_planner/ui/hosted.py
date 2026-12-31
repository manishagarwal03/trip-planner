"""Private, invitation-only serverless adapter for the existing conversation flow."""
import base64
import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from secrets import token_urlsafe
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from cryptography.fernet import Fernet

from scripts.benchmark_agent_tools import safe_metric
from scripts.routing_diagnostics import safe_routing
from trip_planner.models.conversation import ConversationState
from trip_planner.ui.api import ChatRequest, STATIC, conversation_snapshot
from trip_planner.ui.hosted_store import RedisREST, SessionStore, StoreError, Busy, TTL

COOKIE = "__Host-trip_session"
MODELS = {"Concierge": "gpt-4.1", "Specialists": "gemini-3.6-flash"}


@dataclass(frozen=True)
class HostedConfig:
    origin: str
    users: dict[str, str]  # SHA-256 digests of independently generated high-entropy passwords.
    key: bytes
    store: SessionStore

    @classmethod
    def from_env(cls):
        if os.getenv("TRIP_SESSION_RETENTION_CONFIRMED") != "true":
            raise ValueError("Session retention must be enabled explicitly")
        origin = os.environ["TRIP_ALLOWED_ORIGIN"]
        p = urlsplit(origin)
        if (p.scheme != "https" or not p.hostname or p.username or p.password
                or p.path or p.query or p.fragment or p.port not in (None, 443)
                or origin != "https://" + p.netloc):
            raise ValueError("Specify one HTTPS origin without a trailing slash")
        users = json.loads(os.environ["TRIP_TESTER_HASHES"])
        if not isinstance(users, dict) or not 1 <= len(users) <= 30 or not all(
                isinstance(u, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", u)
                and isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d)
                for u, d in users.items()):
            raise ValueError("Invalid tester configuration")
        key = os.environ["TRIP_SESSION_KEY"].encode()
        Fernet(key)
        limit = int(os.getenv("TRIP_DAILY_TURN_LIMIT", "30"))
        if not 1 <= limit <= 100:
            raise ValueError("Invalid daily limit")
        return cls(origin, users, key, SessionStore(RedisREST(
            os.environ["UPSTASH_REDIS_REST_URL"], os.environ["UPSTASH_REDIS_REST_TOKEN"]),
            key, limit))

    def authenticate(self, header):
        try:
            scheme, encoded = header.split(" ", 1)
            if scheme.lower() != "basic" or len(encoded) > 512:
                return None
            user, password = base64.b64decode(encoded, validate=True).decode().split(":", 1)
            candidate = hashlib.sha256(password.encode()).hexdigest()
            if hmac.compare_digest(self.users.get(user, "0"*64), candidate) and user in self.users:
                return user
        except (ValueError, UnicodeError):
            pass
        return None

    def bind(self, purpose, username, cookie):
        return hmac.new(self.key, (purpose + "\0" + username + "\0" + cookie).encode(),
                        hashlib.sha256).hexdigest()


def build_chat():
    """Lazy imports preserve the existing model and task configuration."""
    from trip_planner.llm import LLMOverrides
    from trip_planner.services.conversation_runtime import ConversationRuntime
    from trip_planner.flows.conversation import TripConversation
    from trip_planner.services.direct_lookup import DirectLookupSession
    from trip_planner.services.live_research import LiveToolPolicy
    runtime = ConversationRuntime(
        LLMOverrides(provider="gemini", model=MODELS["Specialists"], max_tokens=8192, temperature=0.2),
        router_overrides=LLMOverrides(provider="openai", model=MODELS["Concierge"],
                                     max_tokens=4096, temperature=0),
        max_iter=8, verbose=False)
    return TripConversation(runtime, live_policy=LiveToolPolicy(),
                            direct_lookups=DirectLookupSession(flight_limit=0, maps_limit=0))


def create_hosted_app(config=None, chat_factory=build_chat):
    app = FastAPI(title="Trip Planner — Private Beta", docs_url=None, redoc_url=None, openapi_url=None)

    @lru_cache(maxsize=1)
    def settings():
        return config or HostedConfig.from_env()

    @app.middleware("http")
    async def protect(request: Request, call_next):
        try:
            cfg = settings()
        except Exception:
            return JSONResponse({"detail": "Hosted planner is not configured."}, status_code=503,
                                headers={"Cache-Control": "no-store"})
        if request.headers.get("host") != urlsplit(cfg.origin).netloc:
            return JSONResponse({"detail": "Use the invited planner URL."}, status_code=403)
        username = cfg.authenticate(request.headers.get("authorization", ""))
        if username is None:
            return JSONResponse({"detail": "Invited testers only."}, status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="Trip Planner Private Beta", charset="UTF-8"',
                                         "Cache-Control": "no-store"})
        origin = request.headers.get("origin")
        if (origin and origin != cfg.origin) or (request.method == "POST" and origin != cfg.origin):
            return JSONResponse({"detail": "Cross-origin request denied."}, status_code=403)
        cookie = request.cookies.get(COOKIE, "")
        fresh = not re.fullmatch(r"[A-Za-z0-9_-]{43}", cookie)
        if fresh:
            cookie = token_urlsafe(32)
        csrf = cfg.bind("csrf", username, cookie)
        if request.url.path.startswith("/api/"):
            supplied = request.headers.get("x-trip-session", "")
            if not supplied.isascii() or not hmac.compare_digest(supplied, csrf):
                return JSONResponse({"detail": "Reload the planner page."}, status_code=403)
        request.state.session = cfg.bind("session", username, cookie)
        request.state.csrf = csrf
        response = await call_next(request)
        if fresh and request.url.path == "/" and response.status_code == 200:
            response.set_cookie(COOKIE, cookie, max_age=TTL, secure=True, httponly=True,
                                samesite="strict", path="/")
        response.headers.update({
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'; object-src 'none'",
        })
        return response

    def load_chat(session):
        state = settings().store.load(session)
        chat = chat_factory()
        if state is not None:
            try:
                chat.state = ConversationState.model_validate(state)
            except Exception:
                raise StoreError("Session cannot be decoded") from None
        return chat

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return ((STATIC / "index.html").read_text(encoding="utf-8")
                .replace("__LOCAL_SESSION_TOKEN__", request.state.csrf)
                .replace("Local session · No chat archive",
                         "Private beta · Encrypted temporary session (24h)")
                .replace("New trips do not replenish the session's lookup limits.",
                         "Live Maps and flights are disabled. Shared daily turn limit applies.")
                .replace("Confirm live prices, travel times and entry requirements before booking. Don't enter private document numbers.",
                         "Beta: trip context is encrypted and expires within 24h of the last saved turn. Questions go to configured AI and search providers. Do not enter private document numbers, payment details or secrets."))

    @app.get("/app.css")
    def css():
        return FileResponse(STATIC / "app.css", media_type="text/css")

    @app.get("/app.js")
    def script():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/api/state")
    def state(request: Request):
        try:
            return conversation_snapshot(load_chat(request.state.session), MODELS)
        except Exception:
            raise HTTPException(503, "Session unavailable. Try again or start a new trip.") from None

    def change(request, payload=None):
        store = settings().store
        session = request.state.session
        lease = None
        try:
            lease = store.acquire(session)
            if payload is None:
                store.reset(session, lease)
                return conversation_snapshot(chat_factory(), MODELS)
            chat = load_chat(session)
            if not store.reserve_turn():
                raise HTTPException(429, "The beta's shared daily turn limit has been reached.")
            try:
                result = chat.ask(payload.message)
                response = {**conversation_snapshot(chat, MODELS),
                            "reply": result.reply, "sources": getattr(result, "sources", []),
                            "actions": [a.value for a in result.actions],
                            "routing": safe_routing(result.routing),
                            "metrics": [safe_metric(m) for m in result.metrics]}
                # Encode before commit. Internal reports and history are never returned to UI.
                encoded = JSONResponse(response)
            except Exception:
                raise HTTPException(502, "Unable to complete this turn. Please try again.") from None
            store.save(session, lease, chat.state.model_dump(mode="json"))
            return encoded
        except Busy:
            raise HTTPException(409, "A turn is already running. Please wait.") from None
        except StoreError:
            raise HTTPException(503, "Session unavailable. Try again or start a new trip.") from None
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(502, "Unable to complete this turn. Please try again.") from None
        finally:
            if lease:
                try:
                    store.release(session, lease)
                except StoreError:
                    pass  # The lease expires even when Redis is temporarily unavailable.

    @app.post("/api/chat")
    def ask(request: Request, payload: ChatRequest):
        if payload.message.startswith("/"):
            raise HTTPException(400, "Use normal travel questions or the New trip button.")
        return change(request, payload)

    @app.post("/api/reset")
    def reset(request: Request):
        return change(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": "Enter a non-empty message of at most 6,000 characters."},
                            status_code=422)
    return app