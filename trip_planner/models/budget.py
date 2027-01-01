"""Illustrative whole-party trip costs. Totals are computed locally, not proposed."""
from typing import Literal

from pydantic import Field
from trip_planner.models.common import DomainModel, Money

CostCategory = Literal["transport", "accommodation", "meals", "activities", "contingency", "other"]


class TripCostItem(DomainModel):
    category: CostCategory
    minimum: Money
    maximum: Money
    assumption: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)