"""Private, invitation-only serverless adapter for the existing conversation flow."""
import base64
import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from secrets import token_urlsafe, token_hex
from time import perf_counter
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool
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
from trip_planner.ui.hosted_evaluation import EvaluationStore, make_record
from trip_planner.ui.session_recording import capture_state, _live_or_uncertain

COOKIE = "__Host-trip_session"
MODELS = {"Concierge": "gpt-4.1", "Specialists": "gemini-3.6-flash"}


@dataclass(frozen=True)
class HostedConfig:
    origin: str
    users: dict[str, str]  # SHA-256 digests of independently generated high-entropy passwords.
    key: bytes
    store: SessionStore
    evaluation: EvaluationStore | None = None
    evaluation_testers: frozenset[str] = frozenset()
    evaluation_research_allowed: bool = False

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
        redis = RedisREST(os.environ["UPSTASH_REDIS_REST_URL"], os.environ["UPSTASH_REDIS_REST_TOKEN"])
        evaluation = None
        testers = frozenset()
        if os.getenv("TRIP_EVAL_ENABLED") == "true":
            testers = frozenset(u.strip() for u in os.getenv("TRIP_EVAL_TESTERS", "").split(",") if u.strip())
            if not testers or not testers <= users.keys():
                raise ValueError("Evaluation testers must be configured invited adults")
            evaluation = EvaluationStore(redis, key, int(os.getenv("TRIP_EVAL_RETENTION_HOURS", "72")))
        return cls(origin, users, key, SessionStore(redis, key, limit), evaluation, testers,
                   os.getenv("TRIP_EVAL_RESEARCH_RETENTION_CONFIRMED") == "true")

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


class HostedChatRequest(ChatRequest):
    record_evaluation: StrictBool = False
    expected_session_active: StrictBool = False


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    rating: Literal["helpful", "needs_improvement"]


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
                return JSONResponse({"detail": "Your planner session needs refreshing.",
                                     "code": "session_refresh_required"}, status_code=403,
                                    headers={"Cache-Control": "no-store"})
        request.state.session = cfg.bind("session", username, cookie)
        request.state.csrf = csrf
        request.state.evaluation_allowed = cfg.evaluation is not None and username in cfg.evaluation_testers
        request.state.evaluation_tester = cfg.bind("evaluation-tester", username, "")
        request.state.evaluation_session = cfg.bind("evaluation-session", username, cookie)
        response = await call_next(request)
        # Match the rolling 24-hour Redis state lifetime after a successful
        # saved turn. Never extend it merely by reading the page or on failure.
        if response.status_code == 200 and (
                (fresh and request.url.path == "/")
                or request.url.path == "/api/chat" and request.method == "POST"):
            response.set_cookie(COOKIE, cookie, max_age=TTL, secure=True, httponly=True,
                                samesite="strict", path="/")
        response.headers.update({
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' https://upload.wikimedia.org; connect-src 'self' https://commons.wikimedia.org; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'; object-src 'none'",
        })
        return response

    def load_chat(session, *, include_metadata=False):
        state, metadata = settings().store.load_entry(session)
        chat = chat_factory()
        if state is not None:
            try:
                chat.state = ConversationState.model_validate(state)
            except Exception:
                raise StoreError("Session cannot be decoded") from None
        if include_metadata:
            # Old sessions have no provenance flag. Start a new trip to enable generated-content capture.
            if not isinstance(metadata, dict) or not metadata.get("trip_id"):
                metadata = {"trip_id": token_hex(16), "uncertain": state is not None}
            return chat, metadata, state is not None
        return chat

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        html = ((STATIC / "index.html").read_text(encoding="utf-8")
                .replace("__LOCAL_SESSION_TOKEN__", request.state.csrf)
                .replace("Local session · No chat archive",
                         "Private beta · Encrypted temporary session (24h)")
                .replace("New trips do not replenish the session's lookup limits.",
                         "Live Maps and flights are disabled. Shared daily turn limit applies.")
                .replace("Confirm live prices, travel times and entry requirements before booking. Don't enter private document numbers.",
                         "Beta: trip context is encrypted and expires within 24h of the last saved turn. Questions go to configured AI and search providers. Do not enter private document numbers, payment details or secrets."))
        if request.state.evaluation_allowed:
            hours = settings().evaluation.ttl // 3600
            research = ("Generated replies and reports may be included when permitted."
                        if settings().evaluation_research_allowed else "Research replies and report content may be omitted.")
            notice = (f'<section class="evaluation-consent"><label><input type="checkbox" id="evaluation-consent"> '
                      f'Opt in to quality review for each message sent while checked (adults only).</label>'
                      f'<p class="subtle">The owner can export your prompt, permitted reply, existing and updated trip facts, '
                      f'reports and diagnostics for {hours} hours. {research} '
                      f'Reset does not delete evaluation records; uncheck to stop future recording. '
                      f'Exported copies must be deleted separately. Do not include private identifiers or secrets.</p></section>')
            html = html.replace('<p class="privacy">', notice + '<p class="privacy">', 1)
        return html

    @app.get("/app.css")
    def css():
        return FileResponse(STATIC / "app.css", media_type="text/css")

    @app.get("/app.js")
    def script():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/api/state")
    def state(request: Request):
        try:
            chat, _, present = load_chat(request.state.session, include_metadata=True)
            return {**conversation_snapshot(chat, MODELS), "session_active": present}
        except Exception:
            raise HTTPException(503, "Session unavailable. Try again or start a new trip.") from None

    def change(request, payload=None):
        cfg = settings()
        store = cfg.store
        session = request.state.session
        lease = None
        started = perf_counter()
        chat = metadata = before = after = response = None
        attempted = False
        recording = bool(payload and payload.record_evaluation and request.state.evaluation_allowed)

        def snapshot(chat, full=False):
            try:
                return capture_state(chat.state, chat.direct_lookups.metrics(), include_content=full)
            except Exception:
                return None

        def archive(result=None, error_type=None):
            if not recording or not attempted:
                return {"status": "not_requested"}
            try:
                row = make_record(message=payload.message, elapsed=perf_counter()-started,
                    result=result, before=before, after=after if result is not None else before,
                    uncertain=bool(metadata.get("uncertain", True)) if metadata else True,
                    research_allowed=cfg.evaluation_research_allowed,
                    tester_ref=request.state.evaluation_tester,
                    session_ref=request.state.evaluation_session,
                    trip_id=metadata["trip_id"] if metadata else token_hex(16),
                    error_type=error_type)
                row["models"] = MODELS
                rid = cfg.evaluation.save(row)
                return {"status": "recorded", "record_id": rid}
            except Exception:
                # Diagnostics must not invalidate a successful paid turn.
                return {"status": "unavailable"}

        try:
            lease = store.acquire(session)
            if payload is None:
                store.reset(session, lease)
                return {**conversation_snapshot(chat_factory(), MODELS), "session_active": False}
            chat, metadata, present = load_chat(session, include_metadata=True)
            # A stale page must not turn a revision into a new trip. Check
            # before reserving the daily limit or running any model/provider.
            if payload.expected_session_active and not present:
                return JSONResponse({"detail": "Your previous trip session has expired.",
                                     "code": "session_expired"}, status_code=409)
            if not store.reserve_turn():
                raise HTTPException(429, "The beta's shared daily turn limit has been reached.")
            # Track provenance even while evaluation consent is unchecked; never archive unchecked turns.
            track = cfg.evaluation is not None and request.state.evaluation_allowed
            full = recording and cfg.evaluation_research_allowed and not metadata.get("uncertain", True)
            if track:
                before = snapshot(chat, full)
            attempted = True
            try:
                result = chat.ask(payload.message)
                response = {**conversation_snapshot(chat, MODELS),
                            "session_active": True, "reply": result.reply, "sources": getattr(result, "sources", []),
                            "actions": [a.value for a in result.actions],
                            "routing": safe_routing(result.routing),
                            "metrics": [safe_metric(m) for m in result.metrics]}
                presentation = getattr(result, "presentation", None)
                if presentation is not None:
                    response["presentation"] = presentation.model_dump(mode="json")
                if track:
                    after = snapshot(chat, full)
                    metadata["uncertain"] = bool(metadata.get("uncertain", True)) or _live_or_uncertain(response, before, after)
                else:
                    metadata["uncertain"] = True
                # Verify response serializable before committing.
                JSONResponse(response)
            except Exception:
                archive(error_type="TurnFailed")
                raise HTTPException(502, "Unable to complete this turn. Please try again.") from None
            try:
                store.save(session, lease, chat.state.model_dump(mode="json"), evaluation=metadata)
            except Exception:
                archive(error_type="SessionCommitFailed")
                raise
            if recording:
                response["evaluation"] = archive(response)
            return JSONResponse(response)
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
                    pass

    @app.post("/api/chat")
    def ask(request: Request, payload: HostedChatRequest):
        if payload.message.startswith("/"):
            raise HTTPException(400, "Use normal travel questions or the New trip button.")
        if payload.record_evaluation and not request.state.evaluation_allowed:
            raise HTTPException(403, "Evaluation recording is not enabled for this account.")
        return change(request, payload)

    @app.post("/api/evaluation/feedback")
    def feedback(request: Request, payload: FeedbackRequest):
        if not request.state.evaluation_allowed:
            raise HTTPException(403, "Evaluation recording is not enabled for this account.")
        try:
            accepted = settings().evaluation.feedback(payload.record_id, request.state.evaluation_session,
                                                       payload.rating)
        except StoreError:
            raise HTTPException(503, "Feedback storage unavailable.") from None
        if not accepted:
            raise HTTPException(404, "Feedback unavailable, expired or already submitted.")
        return {"status": "recorded"}

    @app.post("/api/reset")
    def reset(request: Request):
        return change(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": "Enter a non-empty message of at most 6,000 characters."},
                            status_code=422)
    return app