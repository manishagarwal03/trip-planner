"""Versioned, provider-independent evaluation cases and validation.

This module describes expectations, not a scoring engine or a runtime policy.
It neither imports CrewAI nor calls a model or tool.
"""
from datetime import date
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
import json

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "experiments/evaluation/travel_cases_v1.json"
CapabilityName = Literal["discovery", "transport", "hotel", "visa", "itinerary", "complete"]
ToolName = Literal["search", "extract", "places", "route", "matrix", "flights"]
Profile = Literal["web_only", "live_maps", "live_flights"]
Suite = Literal["smoke", "regression", "challenge", "live"]
Dimension = Literal["correctness", "faithfulness", "constraints", "relevance", "completeness", "user_experience"]
LIVE_MAPS = {"places", "route", "matrix"}

class Definition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class ContextCheck(Definition):
    """Dotted path relative to the JSON-serialized TripContext."""
    path: str = Field(pattern=r"^[a-z_]+(\.[a-z_]+)*$")
    op: Literal["eq", "contains_all", "one_of", "not_null"]
    value: str | int | float | bool | None | list[str | int | float | bool | None] = None

    @model_validator(mode="after")
    def valid_operand(self):
        if self.op in {"contains_all", "one_of"}:
            if not isinstance(self.value, list) or not self.value:
                raise ValueError("contains_all/one_of require a nonempty list")
        elif self.op == "not_null" and self.value is not None:
            raise ValueError("not_null takes no operand")
        elif self.op == "eq" and "value" not in self.model_fields_set:
            raise ValueError("eq requires an explicit value, including null")
        return self

class RubricCheck(Definition):
    dimension: Dimension
    criterion: str = Field(min_length=10)
    critical: bool = False

class ToolExpectations(Definition):
    """Expect actual attempts; success/availability assessed separately."""
    required_attempts: list[ToolName] = Field(default_factory=list)
    forbidden_attempts: list[ToolName] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_conflict(self):
        if (set(self.required_attempts) & set(self.forbidden_attempts)
                or len(set(self.required_attempts)) != len(self.required_attempts)
                or len(set(self.forbidden_attempts)) != len(self.forbidden_attempts)):
            raise ValueError("Conflicting or duplicate tool expectations")
        return self

class TurnExpectation(Definition):
    # Order does not matter. Each inner list is an acceptable exact action set.
    # [[]] denotes a direct answer/clarification with no capability.
    allowed_action_sets: list[list[CapabilityName]] = Field(min_length=1)
    context_after: list[ContextCheck] = Field(default_factory=list)
    unchanged_paths: list[str] = Field(default_factory=list)
    tools: ToolExpectations
    # Natural-language criteria can express relative or semantic behavior
    # without forcing a particular destination, phrasing, or recommendation.
    rubric: list[RubricCheck] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_actions(self):
        sets = [frozenset(a) for a in self.allowed_action_sets]
        if len(set(sets)) != len(sets) or any(len(a) != len(s) for a, s in zip(self.allowed_action_sets, sets)):
            raise ValueError("Duplicate action expectations")
        if len({c.path for c in self.context_after}) != len(self.context_after):
            raise ValueError("Duplicate context checks in turn")
        import re
        if any(not re.fullmatch(r"[a-z_]+(\.[a-z_]+)*", p) for p in self.unchanged_paths):
            raise ValueError("Invalid unchanged context path")
        return self

class EvaluationTurn(Definition):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    message: str = Field(min_length=1)
    expect: TurnExpectation

class EvaluationCase(Definition):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1)
    suite: Suite
    profile: Profile
    tags: list[str] = Field(min_length=1)
    turns: list[EvaluationTurn] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_case(self):
        if len({turn.id for turn in self.turns}) != len(self.turns):
            raise ValueError("Duplicate turn IDs in case")
        if (self.profile == "web_only") != (self.suite != "live"):
            raise ValueError("Live cases must be isolated in the live suite")
        allowed = {"search", "extract"}
        if self.profile == "live_maps":
            allowed |= LIVE_MAPS
        elif self.profile == "live_flights":
            allowed.add("flights")
        for turn in self.turns:
            if not set(turn.expect.tools.required_attempts) <= allowed:
                raise ValueError("Required tool is disabled for this profile")
        return self

class EvaluationDataset(Definition):
    schema_version: Literal[1]
    dataset_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    reference_date: date
    cases: list[EvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self):
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case IDs")
        return self

def load_dataset(path: Path | str = DEFAULT_DATASET) -> EvaluationDataset:
    return EvaluationDataset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

def select_cases(dataset: EvaluationDataset, *, suite: str | None = None,
                 case_ids: list[str] | None = None) -> list[EvaluationCase]:
    known = {case.id for case in dataset.cases}
    missing = set(case_ids or []) - known
    if missing:
        raise ValueError("Unknown cases: " + ", ".join(sorted(missing)))
    cases = [c for c in dataset.cases if (suite is None or c.suite == suite)
             and (not case_ids or c.id in case_ids)]
    if not cases:
        raise ValueError("No cases match selection")
    return cases
