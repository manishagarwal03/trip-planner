import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from crewai.events import (
    BaseEventListener,
    LLMCallStartedEvent,
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    AgentReasoningStartedEvent,
    AgentReasoningCompletedEvent,
    AgentReasoningFailedEvent,
)


class LLMTraceListener(BaseEventListener):

    EVENT_TYPES = (
        "llm_started",
        "llm_completed",
        "llm_failed",
        "planning_started",
        "planning_completed",
        "planning_failed",
    )

    CAPTURE_FIELDS = (
        "timestamp",
        "event_id",
        "parent_event_id",
        "previous_event_id",
        "triggered_by_event_id",
        "started_event_id",
        "emission_sequence",
        "task_id",
        "task_name",
        "agent_id",
        "agent_role",
        "model",
        "call_type",
        "usage",
        "token_usage",
        "attempt",
        "ready",
        "plan",
        "error",
    )

    def __init__(self) -> None:

        self._lock = Lock()
        self._records: list[dict[str, Any]] = []
        self._enabled = False

        super().__init__()

    def setup_listeners(self, crewai_event_bus):

        # -----------------------------------------
        # LLM lifecycle events
        # -----------------------------------------

        @crewai_event_bus.on(LLMCallStartedEvent)
        def on_llm_started(source, event):
            self._record(
                "llm_started",
                event,
            )

        @crewai_event_bus.on(LLMCallCompletedEvent)
        def on_llm_completed(source, event):
            self._record(
                "llm_completed",
                event,
            )

        @crewai_event_bus.on(LLMCallFailedEvent)
        def on_llm_failed(source, event):
            self._record(
                "llm_failed",
                event,
            )

        # -----------------------------------------
        # Agent planning lifecycle events
        # -----------------------------------------

        @crewai_event_bus.on(AgentReasoningStartedEvent)
        def on_planning_started(source, event):
            self._record(
                "planning_started",
                event,
            )

        @crewai_event_bus.on(AgentReasoningCompletedEvent)
        def on_planning_completed(source, event):
            self._record(
                "planning_completed",
                event,
            )

        @crewai_event_bus.on(AgentReasoningFailedEvent)
        def on_planning_failed(source, event):
            self._record(
                "planning_failed",
                event,
            )

    def _record(
        self,
        event_type: str,
        event: Any,
    ) -> None:

        with self._lock:

            if not self._enabled:
                return

            fields = getattr(
                type(event),
                "model_fields",
                {},
            )

            record = {
                "sequence": len(self._records) + 1,
                "event_type": event_type,
                "event_class": type(event).__name__,
                "captured_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "available_fields": list(fields),
            }

            # Capture only explicitly allowed metadata.
            # Avoid serializing complete event objects.

            for name in self.CAPTURE_FIELDS:

                if name in fields:

                    record[name] = getattr(
                        event,
                        name,
                        None,
                    )

            self._records.append(record)

    def start(self) -> None:

        with self._lock:

            self._records.clear()
            self._enabled = True

    def stop(self) -> None:

        with self._lock:

            self._enabled = False

    def snapshot(self) -> list[dict[str, Any]]:

        with self._lock:

            return [
                dict(record)
                for record in self._records
            ]

    def summary(self) -> dict[str, int]:

        counts = Counter(
            record["event_type"]
            for record in self.snapshot()
        )

        return {
            event_type: counts[event_type]
            for event_type in self.EVENT_TYPES
        }

    def print_timeline(self) -> None:
        records = self.snapshot()

        print("\nEVENT TIMELINE")
        print("=" * 70)

        for record in records:

            sequence = record["sequence"]
            event_type = record["event_type"]
            timestamp = record["captured_at"]

            print(
                f"{sequence:03d} | "
                f"{timestamp} | "
                f"{event_type}"
            )

            for field in (
                "emission_sequence",
                "model",
                "agent_role",
                "call_type",
                "attempt",
                "ready",
                "error",
            ):

                value = record.get(field)

                if value is not None:
                    print(f"      {field}: {value}")

            if record.get("plan"):

                print("\n      GENERATED PLAN")
                print("      " + "-" * 60)
                print(record["plan"])
                print("      " + "-" * 60)

    def save(self, path: Path) -> None:

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "summary": self.summary(),
            "events": self.snapshot(),
        }

        path.write_text(
            json.dumps(
                payload,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )


llm_trace_listener = LLMTraceListener()