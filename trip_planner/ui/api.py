"""Local, single-process test UI; optional restricted diagnostic recording."""
from pathlib import Path
from secrets import token_urlsafe, compare_digest
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field

from scripts.benchmark_agent_tools import safe_metric
from scripts.routing_diagnostics import safe_routing

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=6000)


def conversation_snapshot(chat, models=None):
    ctx = chat.state.context
    # Confirmed user/trip facts only. Never serialize history, reports,
    # evidence, provider payloads or the internal ConversationState.
    return {
        "context": ctx.model_dump(mode="json", include={
            "origin", "origin_country", "destination", "destination_country",
            "duration_days", "start_date", "return_date", "travel_window", "party_size",
            "travellers", "travel_scope", "max_drive_hours", "base_city",
            "constraints", "preferences", "passport_nationalities", "residence_country",
            "residence_status", "places_of_interest", "mobility_preferences",
            "accommodation_preferences"
        }, exclude_none=True),
        "pending": [{"action": p.action.value, "field": p.required_field}
                    for p in chat.state.pending_actions],
        "budget": chat.direct_lookups.metrics(),
        "models": models or {},
    }


def create_app(chat, *, port=8765, models=None, recorder=None):
    """Reuse exactly one existing TripConversation and its shared lookup budget.

    Optional recorder archives only permitted testing text and safe metrics.
    A lock prevents concurrent changes to the
    conversation and lookup counters. Reset uses the existing reset method;
    it intentionally doesn't grant a fresh paid-provider budget.
    """
    app = FastAPI(title="Trip Planner", docs_url=None, redoc_url=None, openapi_url=None)
    lock = Lock()
    token = token_urlsafe(32)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Protect the loopback UI from DNS rebinding and cross-origin actions.
        host = request.headers.get("host", "")
        allowed_hosts = {f"{h}:{port}" for h in LOCAL_HOSTS}
        allowed_origins = {f"http://{h}:{port}" for h in LOCAL_HOSTS}
        if host not in allowed_hosts:
            return JSONResponse({"detail":"Local UI only."}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin not in allowed_origins:
            return JSONResponse({"detail":"Cross-origin request denied."}, status_code=403)
        if request.url.path.startswith("/api/") and not compare_digest(
                request.headers.get("x-trip-session", ""), token):
            return JSONResponse({"detail":"Reload the local planner page."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' https://upload.wikimedia.org; "
            "connect-src 'self' https://commons.wikimedia.org; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'")
        return response

    def snapshot():
        return conversation_snapshot(chat, models)

    def take_lock():
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "A turn is in progress. Please wait.")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8").replace("__LOCAL_SESSION_TOKEN__", token)

    @app.get("/app.css", include_in_schema=False)
    def css():
        return FileResponse(STATIC / "app.css", media_type="text/css")

    @app.get("/app.js", include_in_schema=False)
    def script():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/api/state")
    def state():
        take_lock()
        try:
            return snapshot()
        finally:
            lock.release()

    def recording_snapshot():
        if recorder is None or not recorder.enabled:
            return None
        from trip_planner.ui.session_recording import capture_state
        try:
            return capture_state(chat.state, chat.direct_lookups.metrics(),
                                 include_content=recorder.research_retention_confirmed
                                 and not recorder.live_or_uncertain_seen)
        except Exception:
            # Snapshot failure must not alter the conversation or expose data.
            return None

    def record_turn(message, elapsed, **kwargs):
        if recorder is not None:
            try:
                recorder.record(message, elapsed, **kwargs)
            except Exception:
                recorder._disable()

    @app.post("/api/chat")
    def ask(payload: ChatRequest):
        if payload.message.startswith("/"):
            raise HTTPException(400, "Use normal travel questions or the New trip button.")
        take_lock()
        started = perf_counter()
        before = recording_snapshot()
        try:
            result = chat.ask(payload.message)
            response = {**snapshot(), "reply": result.reply, "sources": getattr(result, "sources", []),
                    "actions": [a.value for a in result.actions],
                    "routing": safe_routing(result.routing),
                    "metrics": [safe_metric(m) for m in result.metrics]}
            presentation = getattr(result, "presentation", None)
            if presentation is not None:
                response["presentation"] = presentation.model_dump(mode="json")
            record_turn(payload.message, perf_counter() - started, result=response,
                        before=before, after=recording_snapshot())
            return response
        except Exception as exc:
            record_turn(payload.message, perf_counter() - started,
                        error_type=type(exc).__name__, before=before, after=recording_snapshot())
            # FastAPI must not include provider exception text, URLs or input.
            raise HTTPException(502, "Unable to complete this turn. You can try another request.") from None
        finally:
            lock.release()

    @app.post("/api/reset")
    def reset():
        take_lock()
        try:
            chat.reset()
            if recorder is not None:
                recorder.start_trip()
            return snapshot()
        finally:
            lock.release()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail":"Enter a non-empty message of at most 6,000 characters."}, status_code=422)

    return app