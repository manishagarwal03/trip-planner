"""Reusable research policy and run-scoped provenance contracts."""
from typing import Literal

from pydantic import Field

from trip_planner.models.common import DomainModel


class ResearchBudget(DomainModel):
    search_calls: int = Field(default=3, ge=0, le=20)
    extract_calls: int = Field(default=2, ge=0, le=20)
    maps_calls: int = Field(default=0, ge=0, le=20)
    search_results: int = Field(default=3, ge=1, le=5)
    search_content_chars: int | None = Field(default=None, ge=300, le=10000)
    extract_content_chars: int | None = Field(default=None, ge=300, le=10000)


class TravelResearchPolicy(DomainModel):
    discovery: ResearchBudget = Field(default_factory=lambda: ResearchBudget(
        search_calls=4, extract_calls=1,
    ))
    primary: ResearchBudget = Field(default_factory=lambda: ResearchBudget(
        search_calls=3, extract_calls=2, maps_calls=2,
    ))
    local: ResearchBudget = Field(default_factory=lambda: ResearchBudget(
        search_calls=3, extract_calls=2, maps_calls=3,
    ))
    max_discovery_rounds: int = Field(default=2, ge=1, le=3)


class ResearchEvidence(DomainModel):
    evidence_id: str
    stage: str
    scope: str
    kind: Literal["search", "extract", "maps", "places", "flights"]
    provider: str
    retrieved_at: str
    url: str | None = None
    title: str | None = None
    attribution: str | None = None