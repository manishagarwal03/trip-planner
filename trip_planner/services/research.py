"""In-memory research ledger. No provider content is persisted here."""
from collections import Counter
from uuid import uuid4

from trip_planner.models.research import ResearchBudget, ResearchEvidence
from trip_planner.services.tool_payload import serialize_tool_payload

class ResearchSession:
    def __init__(self, stage: str, scope: str, budget: ResearchBudget, *,
                 visa_country: str | None = None):
        self.stage = stage
        self.scope = scope
        self.budget = budget
        self.visa_country = visa_country
        self.calls = Counter()
        self.denied = Counter()
        self.failures = Counter()
        self.evidence: dict[str, ResearchEvidence] = {}
        self.discovered_urls: set[str] = set()
        self.map_routes: dict[str, dict] = {}
        self.discovery_geography_text: dict[str, str] = {}  # transient, never exported
        self.visa_extracts: dict[str, str] = {}  # transient, never in metrics or state
        self._prefix = uuid4().hex[:12]
        self.required_research = ()
        self.recovery_allowed = None
        self.recovery_calls = Counter()
        self.web_tool_events = []
        self.tool_payload_events = []
        self.tool_exposures = []
        self.live = None  # Optional task-scoped agent tool session (3.3F).

    def __deepcopy__(self, memo):
        # CrewAI/Pydantic may copy tool objects. Copies must share the
        # same quota and evidence ledger within this execution session.
        return self

    def reserve(self, kind: str) -> bool:
        limit = getattr(self.budget, f"{kind}_calls")
        if (self.recovery_allowed is not None and (kind not in self.recovery_allowed or self.recovery_calls[kind])) or self.calls[kind] >= limit:
            self.denied[kind] += 1
            return False
        self.calls[kind] += 1
        if self.recovery_allowed is not None:
            self.recovery_calls[kind] += 1
        return True

    def record(self, kind: str, data: dict) -> dict:
        """Attach identifiers only to actually retrieved, usable results."""
        if data.get("status") not in ("ok", "partial"):
            self.failures[kind] += 1
            return data
        if kind == "maps":
            if data.get("status") == "ok" and data.get("distance_meters") is not None and data.get("duration_seconds") is not None:
                data["evidence_id"] = self._add(kind, data)
                self.map_routes[data["evidence_id"]] = {
                    key: data.get(key) for key in ("origin", "destination", "travel_mode",
                        "distance_meters", "duration_seconds", "origin_match", "destination_match")
                }
            return data
        if not data.get("results"):
            self.failures[kind] += 1
        if data.get("status") == "partial":
            self.failures[kind] += 1
        for item in data.get("results", []):
            if not item.get("url") or not str(item.get("content", "")).strip():
                continue
            if kind == "search":
                self.discovered_urls.add(item["url"])
            elif item["url"] not in self.discovered_urls:
                continue
            item["evidence_id"] = self._add(kind, data, item)
        return data

    def _add(self, kind, data, item=None):
        item = item or {}
        key = f"{self._prefix}-{len(self.evidence) + 1}"
        self.evidence[key] = ResearchEvidence(
            evidence_id=key, stage=self.stage, scope=self.scope, kind=kind,
            provider=data["provider"], retrieved_at=str(data["retrieved_at"]),
            url=item.get("url"), title=item.get("title"),
            attribution=data.get("attribution"),
        )
        return key

    def valid_ids(self, ids: list[str], kinds=None) -> list[str]:
        return list(dict.fromkeys(
            key for key in ids
            if key in self.evidence
            and (kinds is None or self.evidence[key].kind in kinds)
        ))

    def model_payload(self, kind: str, data: dict) -> str:
        # Legacy research workflows keep their original response format.
        output, event = serialize_tool_payload(kind, data, compact=self.stage.startswith("chat_"))
        if self.stage == "chat_discovery" and kind in {"search", "extract"}:
            import json
            for item in json.loads(output).get("results", []):
                ref = item.get("evidence_id")
                if ref in self.evidence:
                    self.discovery_geography_text[ref] = (
                        str(item.get("title") or "") + "\n" + str(item.get("content") or "")
                    )[:10000]
        if self.stage == "chat_visa" and kind == "extract":
            # Store only the exact bounded text provided to the specialist.
            import json
            for item in json.loads(output).get("results", []):
                if item.get("evidence_id"):
                    self.visa_extracts[item["evidence_id"]] = item.get("content", "")
        self.tool_payload_events.append(event)
        return output

    def metrics(self) -> dict:
        return {
            "scope": self.scope,
            "tool_calls": dict(self.calls),
            "tool_failures": dict(self.failures),
            "tool_denied": dict(self.denied),
            "evidence_count": len(self.evidence),
            "web_tool_events": list(self.web_tool_events),
            "tool_payload_events": list(self.tool_payload_events),
            "tool_exposures": list(self.tool_exposures),
        }