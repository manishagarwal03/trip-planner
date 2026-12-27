"""CrewAI execution adapter; the in-memory flow can be tested with a fake runtime."""
from time import perf_counter
from crewai import Crew, Process

from trip_planner.llm import LLMOverrides
from trip_planner.models.conversation import Capability
from trip_planner.services.research import ResearchSession
from trip_planner.tasks.conversation import get_task_definition
from trip_planner.tasks.chat.router import UnderstandTurnTask

class ConversationRuntime:
    def __init__(self, overrides: LLMOverrides, verbose: bool = False, max_iter: int = 6,
                 router_overrides: LLMOverrides | None = None):
        self.overrides = overrides
        self.router_overrides = router_overrides or overrides
        self.verbose = verbose
        self.max_iter = max_iter

    def _execute(self, agent, task, task_input, expected_type):
        # Fresh runtime agent per task. No shared cumulative token counters.
        started = perf_counter()
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                    memory=False, cache=False, planning=False, tracing=False,
                    verbose=self.verbose)
        result = crew.kickoff(inputs=task_input.to_crew_inputs())
        if not isinstance(result.pydantic, expected_type):
            raise RuntimeError(f"{task.name} returned invalid structured output")
        usage = result.token_usage
        return result.pydantic, {
            "stage": task.name,
            "elapsed_seconds": round(perf_counter() - started, 3),
            "token_usage": usage.model_dump(mode="json") if usage is not None else {},
        }

    def interpret(self, task_input):
        definition = UnderstandTurnTask
        agent = definition.build_agent(self.router_overrides, self.verbose, max_iter=2)
        return self._execute(agent, definition.build(agent), task_input,
                             definition.output_model)

    def research(self, action: Capability, task_input):
        definition = get_task_definition(action)
        agent = definition.build_agent(self.overrides, self.verbose, self.max_iter)
        session = ResearchSession(definition.name, task_input.context.destination or
                                  task_input.context.origin or "trip", definition.budget())
        report, metric = self._execute(agent, definition.build(agent, session),
                                       task_input, definition.output_model)
        metric.update(session.metrics())
        return report, session, metric