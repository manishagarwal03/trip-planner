"""Shared conversational output contract, independent of Flow state."""
from typing import Literal

from pydantic import Field
from trip_planner.models.common import DomainModel

class Finding(DomainModel):
    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class SpecialistReport(DomainModel):
    # Explicit discriminator preserves concrete report types on state round trips.
    report_type: Literal["generic"] = "generic"
    findings: list[Finding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    follow_up_question: str | None = None
