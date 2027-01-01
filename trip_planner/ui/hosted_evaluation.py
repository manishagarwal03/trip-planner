"""Permission-gated hosted diagnostics; independent from active trip state."""
import json
import re
from collections import Counter
from datetime import datetime, timezone
from secrets import token_hex

from cryptography.fernet import Fernet, InvalidToken

from trip_planner.ui.hosted_store import StoreError
from trip_planner.ui.session_recording import (
    _clean, _test_text, _without_report_content, _live_or_uncertain,
    _safe_conversation, request_outcome,
)

PREFIX = "trip-beta:eval:v1:"
MAX_RECORD = 384 * 1024
MAX_HOURS = 168
ID = re.compile(r"[0-9a-f]{32}")


def utcnow():
    return datetime.now(timezone.utc)


def make_record(*, message, elapsed, result, before, after, uncertain,
                research_allowed, tester_ref, session_ref, trip_id,
                error_type=None):
    """Reuse the local recorder's redaction/provenance checks, not its file writer."""
    uncertain = uncertain or _live_or_uncertain(result, before, after)
    full = research_allowed and not uncertain
    if not full:
        before, after = _without_report_content(before), _without_report_content(after)
    row = {
        "schema_version": 1, "record_id": token_hex(16),
        "tester_ref": tester_ref, "session_ref": session_ref, "trip_id": trip_id,
        "timestamp": utcnow().isoformat(), "elapsed_seconds": round(elapsed, 3),
        "prompt": _test_text(message), "state_before": before, "state_after": after,
        "report_content_mode": "permitted_generated" if full else "metadata_only",
        "live_or_uncertain_seen": uncertain, "consent": "explicit_per_turn",
        "status": "completed" if result is not None else "failed",
        "request_outcome": request_outcome(result),
        "metrics_available": result is not None,
        "actions": [], "routing": {}, "metrics": [], "reply": None,
        "reply_recorded": False,
    }
    if result is None:
        row.update(error_type=error_type or "TurnFailed", reply_omission_reason="turn_failed",
                   budget=before["budget"] if before else {})
        return row
    row.update(actions=result["actions"], routing=_clean(result["routing"]),
               metrics=_clean(result["metrics"]), budget=result["budget"],
               pending=result["pending"], supporting_source_count=len(result.get("sources", [])))
    if full or (not uncertain and _safe_conversation(result, research_seen=bool(
            before and (before["reports"] or before["discoveries"]["count"])))):
        row["reply"] = _clean(result["reply"], allow_links=full)
        row["reply_recorded"] = True
        row["reply_redacted"] = row["reply"] != result["reply"]
    else:
        row["reply_omission_reason"] = "research_or_uncertain_provenance"
    return row


class EvaluationStore:
    def __init__(self, redis, key, retention_hours=72):
        if not 1 <= retention_hours <= MAX_HOURS:
            raise ValueError("Invalid evaluation retention")
        self.redis = redis
        self.fernet = Fernet(key)
        self.ttl = retention_hours * 3600

    def _key(self, kind, record_id):
        if not isinstance(record_id, str) or not ID.fullmatch(record_id):
            raise StoreError("Invalid evaluation identifier")
        return PREFIX + kind + ":" + record_id

    def _encode(self, row):
        raw = json.dumps(row, ensure_ascii=False, allow_nan=False).encode()
        if len(raw) > MAX_RECORD:
            raise StoreError("Evaluation record too large")
        return self.fernet.encrypt(raw).decode()

    def save(self, row):
        if len(json.dumps(row, ensure_ascii=False).encode()) > MAX_RECORD:
            # Keep metrics and answer if possible, but explicitly flag reduced report snapshots.
            row = {**row, "state_before": _without_report_content(row["state_before"]),
                   "state_after": _without_report_content(row["state_after"]),
                   "report_content_mode": "size_limited_metadata"}
        key = self._key("turn", row["record_id"])
        if self.redis.call("SET", key, self._encode(row), "NX", "EX", self.ttl) != "OK":
            raise StoreError("Evaluation record not saved")
        return row["record_id"]

    def _read(self, kind, record_id):
        raw = self.redis.call("GET", self._key(kind, record_id))
        if raw is None:
            return None
        try:
            if not isinstance(raw, str) or len(raw) > 600000:
                raise ValueError()
            row = json.loads(self.fernet.decrypt(raw.encode(), ttl=MAX_HOURS*3600))
            if row["record_id"] != record_id:
                raise ValueError()
            return row
        except (InvalidToken, ValueError, KeyError, TypeError):
            raise StoreError("Evaluation record cannot be decoded") from None

    def feedback(self, record_id, session_ref, rating):
        row = self._read("turn", record_id)
        if (row is None or row.get("session_ref") != session_ref
                or row.get("status") != "completed" or rating not in {"helpful", "needs_improvement"}):
            return False
        remaining = self.redis.call("TTL", self._key("turn", record_id))
        if not isinstance(remaining, int) or remaining <= 0:
            return False
        feedback = {"record_id": record_id, "rating": rating, "timestamp": utcnow().isoformat()}
        return self.redis.call("SET", self._key("feedback", record_id),
                               self._encode(feedback), "NX", "EX", remaining) == "OK"

    def export_rows(self):
        # Bounded incremental scan. No KEYS or FLUSH commands.
        seen, rows, cursor = set(), [], "0"
        for _ in range(1000):
            cursor, keys = self.redis.call("SCAN", cursor, "MATCH", PREFIX+"turn:*", "COUNT", 100)
            for key in keys:
                if not isinstance(key, str) or not key.startswith(PREFIX+"turn:"):
                    continue
                rid = key.removeprefix(PREFIX+"turn:")
                if not ID.fullmatch(rid) or rid in seen:
                    continue
                seen.add(rid)
                if len(seen) > 2000:
                    raise StoreError("Export limit exceeded")
                row = self._read("turn", rid)
                if row is not None:
                    feedback = self._read("feedback", rid)
                    if feedback:
                        row["feedback"] = feedback
                    rows.append(row)
            if str(cursor) == "0":
                return sorted(rows, key=lambda r: (r["timestamp"], r["record_id"]))
        raise StoreError("Export scan limit exceeded")


def summarize(rows):
    usage, calls, ratings = Counter(), Counter(), Counter()
    for row in rows:
        for metric in row["metrics"]:
            usage.update(metric.get("token_usage", {}))
            calls.update(metric.get("tool_calls", {}))
        if row.get("feedback"):
            ratings[row["feedback"]["rating"]] += 1
    return {
        "exported_at": utcnow().isoformat(), "turns": len(rows),
        "testers": len({r["tester_ref"] for r in rows}),
        "trips": len({r["trip_id"] for r in rows}),
        "failed_turns": sum(r["status"] == "failed" for r in rows),
        "request_outcomes": dict(Counter(request_outcome(None if r["status"] == "failed" else r)
                                         for r in rows)),
        "replies_recorded": sum(r["reply_recorded"] for r in rows),
        "replies_omitted": sum(not r["reply_recorded"] for r in rows),
        "research_incomplete_turns": sum(any(m.get("research_contract_status") == "incomplete"
                                            for m in r["metrics"]) for r in rows),
        "handled_failed_turns": sum(any(m.get("failed") for m in r["metrics"]) or
                                    bool(r["routing"].get("context_extraction_failed")) for r in rows),
        "synthesis_fallback_turns": sum(any(m.get("synthesis_status") == "fallback"
                                            for m in r["metrics"]) for r in rows),
        "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in rows), 3),
        "reported_token_usage": dict(usage), "research_tool_calls": dict(calls),
        "feedback": dict(ratings),
        "limitations": "Only consented retained records. Failed calls may have no metrics. "
                       "Provider payloads, live/uncertain replies and raw sources omitted. No factual score.",
    }