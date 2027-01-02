"""Opt-in local per-turn snapshots; never persist raw provider payloads."""
import json
import logging
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex
from copy import deepcopy

logger = logging.getLogger(__name__)
_SENSITIVE = re.compile(
    r"(?i)(?:\b(?:api[_ -]?key|password|access[_ -]?token|secret[_ -]?key|"
    r"authorization|passport number|emirates id number)\b|"
    r"\bsk-[\w-]{12,}|\bAIza[\w-]{15,}|\btvly-[\w-]{12,}|"
    r"\bBearer\s+\S{8,}|https?://|\b\d{7,}\b)"
)


def _now():
    return datetime.now(timezone.utc)


def _write(path, text, *, append=False):
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC)
    # Files created by this recorder are private to the current OS user.
    with os.fdopen(os.open(path, flags, 0o600), "a" if append else "w",
                   encoding="utf-8") as f:
        f.write(text)


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def _test_text(value):
    # Defensive omission of obvious credentials/identifiers/URLs, not a
    # general-purpose PII or provider-content detector.
    return "[Text omitted: potentially sensitive or copied source content]" if (
        _SENSITIVE.search(value)
    ) else value


def _safe_conversation(result, *, research_seen):
    """Fail closed: only known, non-research conversational turns qualify."""
    if research_seen or result["actions"]:
        return False
    routing = result["routing"]
    if (routing.get("execution_type") not in {"direct_reply", "clarification"}
            or routing.get("direct_lookup") or routing.get("specialist_live_lookup")):
        return False
    metrics = result["metrics"]
    if not metrics or not any(m.get("stage") == "turn" for m in metrics):
        return False
    for m in metrics:
        if m.get("stage") not in {"understand_turn", "extract_context", "turn"}:
            return False
        if (m.get("live_content_used") or m.get("evidence_count")
                or m.get("provider_attempts") or m.get("research_attempts")
                or any(m.get(k) for k in ("tool_calls", "agent_live_calls",
                    "live_tool_events", "web_tool_events", "tool_exposures"))):
            return False
    return True


# Only generated report content is eligible; exact source extracts and raw
# provider evidence are not part of the persisted report contract.
_RAW_FIELDS = {"rule_quotes", "document_quotes", "raw_content", "content",
               "provider_payload", "raw_payload"}
_LIVE_KINDS = {"places", "route", "matrix", "maps", "flights"}


def _clean(value, *, allow_links=False):
    if isinstance(value, dict):
        return {k: _clean(v, allow_links=allow_links) for k, v in value.items()
                if k not in _RAW_FIELDS}
    if isinstance(value, list):
        return [_clean(v, allow_links=allow_links) for v in value]
    if isinstance(value, str):
        # Remove links from sensitivity matching only in the permission-gated
        # generated content mode. Never preserve URL credentials/query tokens.
        if allow_links:
            value = re.sub(r"https?://[^\s<>\]\)]+",
                           "[source link omitted]", value)
        return _test_text(value)
    return value


def _describe(report, *, include_content):
    data = report.model_dump(mode="json")
    description = {
        "type": type(report).__name__,
        "list_counts": {k: len(v) for k, v in data.items()
                        if isinstance(v, list)},
    }
    if include_content:
        description["generated_content"] = _clean(data, allow_links=True)
    return description


def capture_state(state, budget, *, include_content=False):
    """Detached snapshot, not a state serialization or a persistence API."""
    return {
        "context": _clean(state.context.model_dump(mode="json")),
        "history_count": len(state.history),
        "origin_country_source_count": len(state.origin_country_evidence_ids),
        "recent_research_subject": state.recent_research_subject,
        "activity_reference_pending": state.activity_reference_pending,
        "hotel_reference_present": bool(state.recent_hotel_candidate),
        "pending_actions": [
            {"action": p.action.value, "required_field": p.required_field,
             "candidate_limit": p.candidate_limit, "context_repair": p.context_repair}
            for p in state.pending_actions
        ],
        "discoveries": {
            "count": len(state.discoveries),
            **({"generated_content": [
                _clean(c.model_dump(mode="json"), allow_links=True)
                for c in state.discoveries]} if include_content else {}),
        },
        "reports": {
            action: _describe(report, include_content=include_content)
            for action, report in state.reports.items()
        },
        "evidence_counts": dict(Counter(e.kind for e in state.evidence)),
        "budget": deepcopy(budget),
    }


def _without_report_content(snapshot):
    if snapshot is None:
        return None
    out = deepcopy(snapshot)
    out["discoveries"].pop("generated_content", None)
    for report in out["reports"].values():
        report.pop("generated_content", None)
    return out


def _live_or_uncertain(result, before, after):
    if result is None or before is None or after is None:
        return True
    routing = result["routing"]
    if (routing.get("direct_lookup") or routing.get("specialist_live_lookup")
            or routing.get("execution_type") == "tool"):
        return True
    # Shared counters catch live calls even if a metric is incomplete.
    old = before["budget"].get("calls", {})
    new = after["budget"].get("calls", {})
    if any(old.get(k, 0) != new.get(k, 0) for k in _LIVE_KINDS):
        return True
    metrics = result["metrics"]
    if not any(m.get("stage") == "turn" for m in metrics):
        return True
    for m in metrics:
        stage = m.get("stage", "")
        if stage not in {"understand_turn", "extract_context", "turn"} and not stage.startswith("chat_"):
            return True
        safe_preflight = (stage == "understand_turn" and m.get("safe_preflight_failure") is True
                          and m.get("error_type") in {"ValidationError", "InvalidStructuredOutput"}
                          and not result["actions"] and routing.get("execution_type") == "direct_reply"
                          and all(x.get("stage") in {"understand_turn", "turn"} for x in metrics)
                          and not any(m.get(k) for k in ("tool_calls", "tool_exposures", "web_tool_events",
                                                            "evidence_count", "provider_attempts", "research_attempts")))
        if ((m.get("failed") and not safe_preflight) or m.get("live_content_used")
                or m.get("stage", "").startswith("direct_")
                or m.get("agent_live_calls") or m.get("agent_live_failures")
                or m.get("live_tool_events")
                or any(m.get("tool_calls", {}).get(k, 0) for k in _LIVE_KINDS)):
            return True
    if any(s["evidence_counts"].get(k, 0) for s in (before, after) for k in _LIVE_KINDS):
        return True
    return False


def request_outcome(result):
    """Execution-based outcome, not factual accuracy or user satisfaction."""
    if result is None:
        return "execution_failed"
    metrics = result.get("metrics", [])
    routing = result.get("routing", {})
    if (routing.get("reference_outcome") in {"value_unresolved", "recap_unavailable"}
            or any(m.get("research_contract_status") == "incomplete" or m.get("budget_estimate_complete") is False or m.get("activity_details_missing") is True for m in metrics)):
        return "partial_or_incomplete"
    if (any(m.get("failed") for m in metrics) or routing.get("context_extraction_failed")):
        return "handled_failure"
    if routing.get("execution_type") == "clarification" or routing.get("blocked") or result.get("pending"):
        return "clarification_or_pending"
    return "completed_unverified"


class SessionRecorder:
    """One recorder per local UI process. Caller serializes all operations."""

    def __init__(self, root, models, *, research_retention_confirmed=False):
        self.root = Path(root).resolve()
        self.models = dict(models)
        self.research_retention_confirmed = research_retention_confirmed
        self.path = None
        self.enabled = True
        self.start_trip()

    def start_trip(self):
        if not self.enabled:
            return
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.started = _now()
            name = self.started.strftime("%Y%m%d_%H%M%S_%fZ") + "_" + token_hex(3)
            self.path = self.root / name
            self.path.mkdir(mode=0o700)
            self.turns = 0
            self.failures = 0
            self.research_seen = False
            self.live_or_uncertain_seen = False
            (self.path / "turns").mkdir(mode=0o700)
            self.elapsed = 0.0
            self.usage = Counter()
            self.tools = Counter()
            self.agent_tools = Counter()
            self.omitted = 0
            self.recorded = 0
            self.redacted = 0
            self.incomplete = 0
            self.handled_failures = 0
            self.outcomes = Counter()
            self.synthesis_fallbacks = 0
            self.budget = {}
            _write(self.path / "conversation.md",
                   "# Local UI test conversation\n\n"
                   "Original test prompts only. Generated research content is saved only "
                   "with retention confirmation and no live/uncertain lookup. See turns/ "
                   "for state, reports and metrics.\n\n")
            _write(self.path / "execution.jsonl", "")
            self._summary()
            logger.warning("UI session recording: %s", self.path)
        except OSError:
            self._disable()

    def _disable(self):
        self.enabled = False
        logger.warning("UI session recording stopped: local file write failed. "
                       "Chat remains available; existing artifacts may be incomplete.")

    def record(self, message, elapsed, *, result=None, error_type=None,
               before=None, after=None):
        if not self.enabled:
            return
        self.turns += 1
        self.elapsed += elapsed
        outcome = request_outcome(result)
        self.outcomes[outcome] += 1
        self.live_or_uncertain_seen |= _live_or_uncertain(result, before, after)
        full = self.research_retention_confirmed and not self.live_or_uncertain_seen
        if not full:
            before, after = _without_report_content(before), _without_report_content(after)
        row = {"turn": self.turns, "timestamp": _now().isoformat(),
               "elapsed_seconds": round(elapsed, 3),
               "prompt": _test_text(message), "state_before": before, "state_after": after,
               "report_content_mode": "permitted_generated" if full else "metadata_only",
               "request_outcome": outcome}
        if result is None:
            self.failures += 1
            # Failed turn may already have consumed provider data.
            self.research_seen = True
            row.update(status="failed", error_type=error_type or "UnknownError",
                       actions=[], routing={}, metrics=[],
                       metrics_available=False,
                       budget=after["budget"] if after else {})
            if after:
                self.budget = after["budget"]
            reply = "[Turn failed; see execution.jsonl. No exception payload saved.]"
            self.omitted += 1
            row["reply_recorded"] = False
        else:
            row.update(status="completed", metrics_available=True, actions=result["actions"],
                       routing=result["routing"], metrics=result["metrics"],
                       budget=result["budget"], pending=result["pending"])
            self.budget = result["budget"]
            if (any(m.get("failed") for m in result["metrics"])
                    or result["routing"].get("context_extraction_failed")):
                self.handled_failures += 1
            if any(m.get("synthesis_status") == "fallback" for m in result["metrics"]):
                self.synthesis_fallbacks += 1
            if any(m.get("research_contract_status") == "incomplete"
                   for m in result["metrics"]):
                self.incomplete += 1
            for m in result["metrics"]:
                self.usage.update(m.get("token_usage", {}))
                self.tools.update(m.get("tool_calls", {}))
                self.agent_tools.update(m.get("agent_live_calls", {}))
            if full or (not self.live_or_uncertain_seen and
                        _safe_conversation(result, research_seen=self.research_seen)):
                reply = _clean(result["reply"], allow_links=full)
                self.recorded += 1
                row["reply_recorded"] = True
                row["reply_redacted"] = reply != result["reply"]
                if row["reply_redacted"]:
                    self.redacted += 1
                # Count supporting sources without storing links or provider payloads.
                row["supporting_source_count"] = len(result.get("sources", []))
            else:
                self.research_seen = True
                self.omitted += 1
                row["reply_recorded"] = False
                reply = ("[Reply omitted: research or uncertain provenance. "
                         "Review the live UI; record only your own observations.]")
        row["reply"] = reply if row["reply_recorded"] else None
        if not row["reply_recorded"]:
            row["reply_omission_reason"] = ("turn_failed" if result is None else
                "research_or_uncertain_provenance")
        try:
            # Complete, readable per-turn record and append-only JSONL index.
            _write(self.path / "execution.jsonl",
                   json.dumps(row, ensure_ascii=False) + "\n", append=True)
            _write(self.path / "turns" / f"turn_{self.turns:04d}.json", _json(row) + "\n")
            _write(self.path / "conversation.md",
                   f"## Turn {self.turns}\n\n**User**\n\n{_test_text(message)}\n\n"
                   f"**Assistant**\n\n{reply}\n\n", append=True)
            self._summary()
        except OSError:
            self._disable()

    def _summary(self):
        data = {"started_at": self.started.isoformat(), "updated_at": _now().isoformat(),
                "models": self.models, "turns": self.turns, "failed_turns": self.failures,
                "research_retention_confirmed": self.research_retention_confirmed,
                "live_or_uncertain_seen": self.live_or_uncertain_seen,
                "turn_records": "turns/turn_*.json",
                "research_incomplete_turns": self.incomplete,
                "handled_failed_turns": self.handled_failures,
                "request_outcomes": dict(self.outcomes),
                "synthesis_fallback_turns": self.synthesis_fallbacks,
                "elapsed_seconds": round(self.elapsed, 3),
                "reported_token_usage": dict(self.usage),
                "research_tool_calls": dict(self.tools),
                "agent_live_calls": dict(self.agent_tools),
                "shared_budget_latest": self.budget,
                "conversation_replies_recorded": self.recorded,
                "replies_redacted": self.redacted,
                "replies_fully_recorded": self.recorded - self.redacted,
                "replies_omitted": self.omitted,
                "limitations": "Reported usage may omit failed calls. Live/uncertain research "
                "replies are not recorded. No automated factual score. Budget is process-wide."}
        tmp = self.path / ".summary.tmp"
        _write(tmp, _json(data) + "\n")
        os.replace(tmp, self.path / "summary.json")