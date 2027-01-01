"""Encrypted, short-lived state. No permanent conversation archive."""
import json
import secrets
from datetime import datetime, timezone
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.parse import urlsplit
from cryptography.fernet import Fernet, InvalidToken

TTL = 86400
LEASE = 330  # Longer than the 300-second function duration.
MAX_STATE = 512 * 1024


class StoreError(Exception):
    pass


class Busy(StoreError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RedisREST:
    def __init__(self, url, token):
        p = urlsplit(url)
        if (p.scheme != "https" or not p.hostname or not p.hostname.endswith(".upstash.io")
                or p.username or p.password or p.port not in (None, 443)
                or p.query or p.fragment or p.path not in ("", "/") or not token):
            raise ValueError("Invalid Redis settings")
        self.url = url.rstrip("/")
        self.token = token

    def call(self, *args):
        try:
            req = Request(self.url, data=json.dumps(args).encode(), headers={
                "Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
                method="POST")
            with build_opener(NoRedirect()).open(req, timeout=8) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise StoreError()
            data = json.loads(raw)
            if "error" in data or "result" not in data:
                raise StoreError()
            return data["result"]
        except Exception:
            raise StoreError("Session store unavailable") from None


RELEASE = """if redis.call('GET',KEYS[1]) == ARGV[1] then
return redis.call('DEL',KEYS[1]) else return 0 end"""
SAVE = """if redis.call('GET',KEYS[1]) == ARGV[1] then
redis.call('SET',KEYS[2],ARGV[2],'EX',ARGV[3]); return 1 else return 0 end"""
RESET = """if redis.call('GET',KEYS[1]) == ARGV[1] then
redis.call('DEL',KEYS[2]); return 1 else return 0 end"""
RESERVE = """local n=tonumber(redis.call('GET',KEYS[1]) or '0')
if n>=tonumber(ARGV[1]) then return 0 end
redis.call('INCR',KEYS[1]); redis.call('EXPIRE',KEYS[1],172800); return 1"""


class SessionStore:
    def __init__(self, redis, key, daily_limit=30):
        self.redis = redis
        self.fernet = Fernet(key)
        self.daily_limit = daily_limit

    def _key(self, session, suffix):
        return "trip-beta:v1:" + session + ":" + suffix

    def acquire(self, session):
        token = secrets.token_urlsafe(24)
        if self.redis.call("SET", self._key(session, "lock"), token, "NX", "EX", LEASE) != "OK":
            raise Busy("Turn already running")
        return token

    def release(self, session, lease):
        self.redis.call("EVAL", RELEASE, 1, self._key(session, "lock"), lease)

    def load_entry(self, session):
        value = self.redis.call("GET", self._key(session, "state"))
        if value is None:
            return None, {}
        try:
            if not isinstance(value, str) or len(value) > 800000:
                raise ValueError()
            data = json.loads(self.fernet.decrypt(value.encode(), ttl=TTL))
            if data["session"] != session or data["version"] != 1:
                raise ValueError()
            return data["state"], data.get("evaluation", {})
        except (InvalidToken, ValueError, KeyError, TypeError):
            raise StoreError("Session cannot be decoded; reset trip") from None

    def load(self, session):
        return self.load_entry(session)[0]

    def save(self, session, lease, state, *, evaluation=None):
        raw = json.dumps({"version": 1, "session": session, "state": state,
                          "evaluation": evaluation or {}},
                         ensure_ascii=False, allow_nan=False).encode()
        if len(raw) > MAX_STATE:
            raise StoreError("Session too large; reset trip")
        value = self.fernet.encrypt(raw).decode()
        if self.redis.call("EVAL", SAVE, 2, self._key(session, "lock"),
                           self._key(session, "state"), lease, value, TTL) != 1:
            raise StoreError("Session lease expired")

    def reset(self, session, lease):
        if self.redis.call("EVAL", RESET, 2, self._key(session, "lock"),
                           self._key(session, "state"), lease) != 1:
            raise StoreError("Session lease expired")

    def reserve_turn(self):
        day = datetime.now(timezone.utc).date().isoformat()
        return self.redis.call("EVAL", RESERVE, 1, "trip-beta:v1:daily:" + day,
                               self.daily_limit) == 1