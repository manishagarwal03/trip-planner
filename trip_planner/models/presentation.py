"""Transient, versioned presentation of validated generated research."""
from typing import Literal
from pydantic import Field, model_validator
from trip_planner.models.common import DomainModel

TableKind = Literal["destinations", "hotels", "hotel_comparison", "itinerary", "costs"]


class PresentationTable(DomainModel):
    kind: TableKind
    columns: list[str] = Field(min_length=2, max_length=3)
    rows: list[list[str]] = Field(min_length=2, max_length=14)

    @model_validator(mode="after")
    def rectangular_safe(self):
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Non-rectangular table")
        if any(not cell or len(cell) > 2400 or any(c in cell for c in "|\n\r")
               for row in [self.columns, *self.rows] for cell in row):
            raise ValueError("Unsupported table cell")
        return self

    def markdown(self):
        line = lambda cells: "| " + " | ".join(cells) + " |"
        return "\n".join([line(self.columns), line(["---"] * len(self.columns)),
                          *(line(row) for row in self.rows)])


class AdvisorPresentation(DomainModel):
    version: Literal[1] = 1
    tables: list[PresentationTable] = Field(min_length=1, max_length=4)