"""Preliminary entry research; not a final eligibility decision."""
from typing import Literal

from pydantic import Field
from trip_planner.models.common import DomainModel
from trip_planner.models.specialist import Finding, SpecialistReport


class EntryRequirement(DomainModel):
    destination_country: str = Field(min_length=1)
    passport_nationality: str = Field(min_length=1)
    residence_country: str | None = None
    status: Literal[
        "visa_required", "visa_free", "visa_on_arrival", "evisa", "conditional_exemption", "unresolved"
    ] = "unresolved"
    # Exact excerpts, checked against the task-local official extract.
    rule_quotes: list[str] = Field(default_factory=list)
    document_quotes: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    required_documents: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class VisaResearchReport(SpecialistReport):
    report_type: Literal["visa"] = "visa"
    entry_requirements: list[EntryRequirement] = Field(default_factory=list)
    additional_documents: list[Finding] = Field(default_factory=list)