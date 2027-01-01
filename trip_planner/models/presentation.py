"""Transient, versioned presentation of validated generated research."""
from typing import Literal
from decimal import Decimal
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


class PresentationLink(DomainModel):
    kind: Literal["map_search", "directions", "related_page"]
    url: str = Field(min_length=1, max_length=2048)


class PlaceActions(DomainModel):
    # Both indexes are absent for a single, explicitly rendered place.
    table_index: int | None = Field(default=None, ge=0, le=3)
    row_index: int | None = Field(default=None, ge=0, le=13)
    label: str = Field(min_length=1, max_length=240)
    links: list[PresentationLink] = Field(min_length=1, max_length=3)


class CostBar(DomainModel):
    row_index: int = Field(ge=0, le=13)
    minimum: Decimal = Field(ge=0, le=10**12)
    maximum: Decimal = Field(ge=0, le=10**12)

    @model_validator(mode="after")
    def ordered(self):
        if self.maximum < self.minimum:
            raise ValueError("Inverted cost range")
        return self


class CostChart(DomainModel):
    table_index: int = Field(ge=0, le=3)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    bars: list[CostBar] = Field(min_length=2, max_length=6)


class AdvisorPresentation(DomainModel):
    # Additive response-only extension; canonical Markdown is unchanged.
    version: Literal[1] = 1
    tables: list[PresentationTable] = Field(default_factory=list, max_length=4)
    place_actions: list[PlaceActions] = Field(default_factory=list, max_length=30)
    cost_charts: list[CostChart] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def references_match(self):
        if not self.tables and not self.place_actions:
            raise ValueError("Empty presentation")
        seen = set()
        for item in self.place_actions:
            index = (item.table_index, item.row_index)
            if index == (None, None):
                if item.label in seen:
                    raise ValueError("Duplicate place action")
                seen.add(item.label)
                continue
            if (None in index or index in seen or item.table_index >= len(self.tables)):
                raise ValueError("Invalid place reference")
            table = self.tables[item.table_index]
            if (table.kind not in {"destinations", "hotels", "hotel_comparison"}
                    or item.row_index >= len(table.rows)
                    or table.rows[item.row_index][0] != item.label):
                raise ValueError("Mismatched place reference")
            seen.add(index)
        chart_indexes = set()
        for chart in self.cost_charts:
            if chart.table_index in chart_indexes or chart.table_index >= len(self.tables):
                raise ValueError("Invalid chart reference")
            table = self.tables[chart.table_index]
            if table.kind != "costs" or [b.row_index for b in chart.bars] != list(range(len(table.rows))):
                raise ValueError("Mismatched chart rows")
            chart_indexes.add(chart.table_index)
        return self