"""Reusable input boundary for task-specific data contracts."""

from trip_planner.models.common import DomainModel


class TaskInput(DomainModel):
    """Typed application input, serialized to one CrewAI input placeholder."""

    def to_crew_inputs(self) -> dict[str, str]:
        # Revalidate at the boundary: mutable lists and nested models may
        # have changed since construction.
        validated = type(self).model_validate(
            self.model_dump(mode="python", warnings=False)
        )
        return {"task_input": validated.model_dump_json()}
