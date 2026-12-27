"""Accommodation facts and suggestions; unknown facts stay null."""
from typing import Literal

from pydantic import Field
from trip_planner.models.common import DomainModel, Money
from trip_planner.models.specialist import Finding, SpecialistReport


class HotelOption(DomainModel):
    name: str = Field(min_length=1)
    location: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    estimated_nightly_price: Money | None = None
    price_basis: str | None = None
    price_evidence_ids: list[str] = Field(default_factory=list)
    family_friendly: bool | None = None
    parking_available: bool | None = None
    vegetarian_breakfast: bool | None = None
    amenities: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class HotelResearchReport(SpecialistReport):
    report_type: Literal["hotel"] = "hotel"
    hotels: list[HotelOption] = Field(default_factory=list)
    recommended_areas: list[Finding] = Field(default_factory=list)
