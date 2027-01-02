"""CrewAI execution adapter; the in-memory flow can be tested with a fake runtime."""
from time import perf_counter
from decimal import InvalidOperation
from crewai import Crew, Process
from pydantic import ValidationError

from trip_planner.llm import LLMOverrides, create_llm
from trip_planner.services.response_synthesis import synthesize_once, synthesis_token_budget
from trip_planner.models.conversation import Capability, IntentDecision, ContextExtraction, CombinedTurnDecision, ConversationProposal
from trip_planner.services.research import ResearchSession
from trip_planner.services.research_contract import required_research, evaluate, retryable, TOOL_NAMES
from trip_planner.services.live_research import LiveResearchSession
from trip_planner.services.country_names import exact_country_name
from trip_planner.tasks.conversation import get_task_definition
from trip_planner.tasks.chat.router import UnderstandTurnTask
from trip_planner.tasks.chat.context import ExtractContextTask
from trip_planner.services.conversation_policy import _contains, _value, has_material_context_rejection, actionable_context_rejections
from trip_planner.services.structured_output import safe_validation_errors, validate_context_rows, combined_decision, material_change_requested, normalize_pending_proposal, material_flag_only, can_research_advisory_transport, normalize_research_proposal, needs_context_audit, merge_additive_review_rows, normalize_retained_proposal, confirmed_itinerary_restatement, reviewed_itinerary_restatement, single_pick_needs_choice


class InvalidStructuredOutput(RuntimeError):
    """Only structured contract failures are eligible for an application retry."""
    def __init__(self, message, token_usage=None, *, reason=None):
        super().__init__(message)
        self.token_usage = token_usage or {}
        self.reason = reason


class StructuredExecutionError(RuntimeError):
    def __init__(self, metric):
        super().__init__("Structured output could not be validated")
        self.metric = metric


class ConversationRuntime:
    def __init__(self, overrides: LLMOverrides, verbose: bool = False, max_iter: int = 6,
                 router_overrides: LLMOverrides | None = None):
        self.overrides = overrides
        self.router_overrides = router_overrides or overrides
        self.verbose = verbose
        self.max_iter = max_iter
        # Off by default; only the fixed synthetic benchmark opts in.
        self.context_proposal_observer = None

    def _execute(self, agent, task, task_input, expected_type, *, restricted=False):
        # Fresh runtime agent per task. No shared cumulative token counters.
        started = perf_counter()
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                    memory=False, cache=False, planning=False, tracing=False,
                    verbose=self.verbose and not restricted)
        inputs = task_input.to_crew_inputs()
        # Character counts only, never record the serialized context itself.
        input_payload_chars = sum(len(value) for value in inputs.values())
        instruction_chars = len(task.description) + len(task.expected_output)
        result = crew.kickoff(inputs=inputs)
        usage = result.token_usage
        if not isinstance(result.pydantic, expected_type):
            raise InvalidStructuredOutput(f"{task.name} returned invalid structured output",
                usage.model_dump(mode="json") if usage is not None else {})
        return result.pydantic, {
            "stage": task.name,
            "input_payload_chars": input_payload_chars,
            "instruction_chars": instruction_chars,
            "elapsed_seconds": round(perf_counter() - started, 3),
            "token_usage": usage.model_dump(mode="json") if usage is not None else {},
        }

    def _execute_structured(self, definition, task_input, *, transform=None, max_attempts=2):
        """Bounded application retries for structured contract failures only."""
        started = perf_counter()
        metric = {"stage": definition.name, "token_usage": {}, "structured_attempts": 0,
                  "failed_structured_attempts": 0, "unreported_usage_attempts": 0,
                  "structured_errors": []}

        def add_usage(usage):
            if not usage:
                metric["unreported_usage_attempts"] += 1
            for key, value in usage.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals = metric["token_usage"]
                    totals[key] = totals.get(key, 0) + value

        for attempt in range(1, max_attempts + 1):
            metric["structured_attempts"] = attempt
            usage_recorded = False
            try:
                agent = definition.build_agent(self.router_overrides, self.verbose, max_iter=2)
                task = definition.build(agent)
                output, result_metric = self._execute(agent, task, task_input, definition.output_model)
                add_usage(result_metric.get("token_usage", {}))
                usage_recorded = True
                for key in ("input_payload_chars", "instruction_chars"):
                    if key in result_metric:
                        metric[key] = metric.get(key, 0) + result_metric[key]
                if transform:
                    output = transform(output)
                metric["elapsed_seconds"] = round(perf_counter() - started, 3)
                return output, metric
            except (InvalidStructuredOutput, ValidationError) as exc:
                if not usage_recorded:
                    add_usage(getattr(exc, "token_usage", {}))
                errors = safe_validation_errors(exc)
                if isinstance(exc, InvalidStructuredOutput) and exc.reason == "single_pick_requires_exact_retained_name":
                    errors = [{"location": "selected_candidate", "type": "invalid_reference",
                               "reason": "single_pick_requires_exact_retained_name"}]
                metric["structured_errors"].extend(errors)
                metric["failed_structured_attempts"] += 1
                if attempt == max_attempts:
                    metric.update(failed=True, error_type=type(exc).__name__,
                                  elapsed_seconds=round(perf_counter() - started, 3))
                    raise StructuredExecutionError(metric) from exc
                hint = "; ".join(f"{e['location']}: {e.get('reason', e['type'])}" for e in errors)
                task_input = task_input.model_copy(update={"retry_hint":
                    "Correct these contract errors: " + hint +
                    ". Use only allowed identifiers, exact quotes from the latest message, "
                    "and satisfy all execution-mode requirements."})

    def interpret(self, task_input):
        """One combined call; at most one correction across the entire turn."""
        started = perf_counter()

        def transform(proposal):
            proposal = normalize_retained_proposal(proposal, task_input)
            if single_pick_needs_choice(proposal, task_input):
                raise InvalidStructuredOutput("Choose one exact retained candidate name",
                    reason="single_pick_requires_exact_retained_name")
            decision = combined_decision(proposal, task_input.context, pending_actions=task_input.pending_actions)
            if ((decision.actions or decision.context_extraction_required) and
                    not _contains(task_input.message, decision.intent_quote)):
                raise InvalidStructuredOutput("Intent quote not grounded in latest message")
            return proposal

        try:
            proposal, metric = self._execute_structured(UnderstandTurnTask, task_input, transform=transform)
        except StructuredExecutionError as exc:
            # This task has no research tools; only locally rejected structured outputs reach here.
            exc.metric["safe_preflight_failure"] = True
            unresolved_pick = any(e.get("reason") == "single_pick_requires_exact_retained_name"
                                  for e in exc.metric.get("structured_errors", []))
            return CombinedTurnDecision(execution_type="direct_reply", context_extraction_required=False,
                reply=("I couldn't identify one supported recommendation from our earlier shortlist."
                    if unresolved_pick else "I couldn't reliably interpret that request. Please rephrase it.")), exc.metric

        if self.context_proposal_observer is not None:
            self.context_proposal_observer("initial", proposal)
        raw_proposal = proposal
        proposal = normalize_research_proposal(proposal, task_input.context)
        proposal = normalize_pending_proposal(proposal, task_input.pending_actions)
        metric["resume_pending_ignored"] = raw_proposal.resume_pending and not proposal.resume_pending
        metric["material_context_change_proposed"] = raw_proposal.material_context_change
        advisory_only = material_flag_only(proposal)
        advisory_transport = can_research_advisory_transport(proposal, task_input)
        metric["material_flag_only"] = advisory_only
        metric["context_advisory_transport"] = advisory_transport
        if advisory_transport:
            # A label alone cannot mutate state or manufacture a repair target.
            # Flow restricts this turn to non-mutating, current-message research.
            proposal = proposal.model_copy(update={"material_context_change": False, "updates": []})
        unchanged = []
        validated, rejected = validate_context_rows(proposal, task_input.message,
            context=task_input.context, unchanged=unchanged)
        metric["context_initial_rejected_count"] = len(rejected)
        accepted_fields = {row.field.value for row in validated.updates}
        fields = {row["field"] for row in actionable_context_rejections(
            proposal, task_input.context, rejected)} - accepted_fields - {"unknown_field"}
        repeated_replan = confirmed_itinerary_restatement(proposal, task_input, validated, rejected)
        if repeated_replan:
            proposal = proposal.model_copy(update={"material_context_change": False})
        metric["context_confirmed_restatement"] = repeated_replan
        missing_material = not advisory_only and material_change_requested(proposal) and (
            not validated.updates or (proposal.actions and not has_material_context_rejection(
                [{"field": row.field.value} for row in validated.updates])))
        # Never repeat a successful intent decision merely to optimize wording.
        # Correct rejected context rows or recover a genuinely missing material
        # delta using the same Concierge task, retaining the original intent.
        audit = needs_context_audit(proposal, task_input.context)
        # Semantic (not just schema/quote) review for the accuracy pass. A
        # corrected row can supersede a rejected one, never a grounded value.
        if audit:
            valid_fields = set()
            for row in validated.updates:
                try:
                    _value(row, task_input.current_date,
                           [p.required_field for p in task_input.pending_actions], message=task_input.message)
                    valid_fields.add(row.field.value)
                except (ValueError, InvalidOperation, ValidationError):
                    pass  # retain original rejection if the audit cannot repair it
            fields |= accepted_fields - valid_fields
            accepted_fields = valid_fields
        if (fields or missing_material or audit) and metric["structured_attempts"] == 1:
            hint = ("Retain the original routing intent. Return a complete structured response, "
                    "but only correct these rejected context fields: " + ", ".join(sorted(fields))
                    + ". Copy exact evidence from the latest message, omit unsupported values.")
            if missing_material:
                hint += " A required material delta is missing. Include newly stated required facts; do not repeat old state."
                if proposal.actions == [Capability.ITINERARY]:
                    hint += (" If the user explicitly restated already-confirmed duration or budget for a new plan, "
                             "return those exact quoted rows so the application can verify the no-op; do not invent changes.")
            if audit:
                hint += (" Accuracy review: independently scan the entire latest user message for EVERY explicitly stated "
                         "trip fact and mandatory constraint, even when omitted by the first extraction. "
                         "Return all grounded rows, including explicit origin/destination, nonstop and maximum flight "
                         "duration, party only if explicitly given, and passport/residence. "
                         "For stated land travel or geographic restrictions, capture origin_country, travel_scope, "
                         "mobility_preferences, max_drive_hours and explicit party_size independently, even "
                         "when another row quotes a sentence containing that requirement. "
                         "Do not guess missing facts. Keep original research intent.")
            repair_input = task_input.model_copy(update={"retry_hint": hint})
            try:
                repair, repair_metric = self._execute_structured(UnderstandTurnTask, repair_input, max_attempts=1)
                if self.context_proposal_observer is not None:
                    self.context_proposal_observer("repair", repair)
                corrected, correction_rejected = validate_context_rows(repair, task_input.message,
                    context=task_input.context, unchanged=unchanged)
                if missing_material and reviewed_itinerary_restatement(
                        proposal, repair, task_input, validated, rejected, corrected, correction_rejected):
                    proposal = proposal.model_copy(update={"material_context_change": False})
                    metric["context_confirmed_restatement"] = True
                additions = []
                for row in corrected.updates:
                    if (row.field.value in accepted_fields or
                            not (missing_material or audit or row.field.value in fields)):
                        continue
                    if audit:
                        try:
                            _value(row, task_input.current_date,
                                   [p.required_field for p in task_input.pending_actions], message=task_input.message)
                        except (ValueError, InvalidOperation, ValidationError):
                            continue
                    additions.append(row)
                # Replacing invalid original rows is allowed only after the
                # narrowly scoped audit and a successful local validation.
                fixed = {row.field.value for row in additions}
                retained = [row for row in validated.updates if row.field.value not in fixed]
                additions = additions[:24-len(retained)]
                fixed = {row.field.value for row in additions}
                retained = [row for row in validated.updates if row.field.value not in fixed]
                validated = ContextExtraction(updates=(retained + additions)[:24])
                if audit:
                    validated = merge_additive_review_rows(
                        validated, corrected, accepted_fields, task_input.current_date,
                        {p.required_field for p in task_input.pending_actions})
                rejected = [row for row in rejected if row["field"] not in fixed]
            except StructuredExecutionError as exc:
                repair_metric = exc.metric
            except Exception as exc:
                repair_metric = {"structured_attempts": 1, "failed_structured_attempts": 1,
                                 "unreported_usage_attempts": 1,
                                 "structured_errors": [{"location": "repair", "type": type(exc).__name__}]}
            for key in ("structured_attempts", "failed_structured_attempts", "unreported_usage_attempts"):
                metric[key] += repair_metric.get(key, 0)
            for key in ("input_payload_chars", "instruction_chars"):
                if key in repair_metric:
                    metric[key] = metric.get(key, 0) + repair_metric[key]
            for key, value in repair_metric.get("token_usage", {}).items():
                metric["token_usage"][key] = metric["token_usage"].get(key, 0) + value
            metric["structured_errors"].extend(repair_metric.get("structured_errors", []))

        decision = combined_decision(proposal, task_input.context, pending_actions=task_input.pending_actions,
                                     validated=validated, rejected=rejected)
        metric.update(context_unchanged_fields=list(dict.fromkeys(unchanged)),
                      context_rejected_updates=rejected,
                      context_handled_inline=True,
                      elapsed_seconds=round(perf_counter() - started, 3))
        # Missing material facts are handled by Flow, before any live execution.
        return decision, metric

    def extract_context(self, task_input):
        """Legacy split adapter; not used by production combined turns."""
        started = perf_counter()
        proposal, metric = self._execute_structured(ExtractContextTask, task_input)
        if self.context_proposal_observer is not None:
            self.context_proposal_observer("initial", proposal)
        unchanged = []
        result, rejected = validate_context_rows(proposal, task_input.message,
            context=task_input.context, unchanged=unchanged)
        # One targeted repair at most. Keep valid updates even when repair fails.
        metric["context_initial_rejected_count"] = len(rejected)
        accepted_fields = {u.field.value for u in result.updates}
        fields = {r["field"] for r in rejected} - accepted_fields - {"unknown_field"}
        if fields and metric["structured_attempts"] == 1:
            repair_input = task_input.model_copy(update={"retry_hint":
                "Correct ONLY these fields with exact nonempty quotes of at most 500 characters: "
                + ", ".join(sorted(fields)) + ". Omit any field not explicitly supported."})
            try:
                repair, repair_metric = self._execute_structured(
                    ExtractContextTask, repair_input, max_attempts=1)
                if self.context_proposal_observer is not None:
                    self.context_proposal_observer("repair", repair)
                repaired, _ = validate_context_rows(repair, task_input.message,
                    context=task_input.context, unchanged=unchanged)
                additions = [u for u in repaired.updates if u.field.value in fields]
                additions = additions[:24-len(result.updates)]
                result = ContextExtraction(updates=result.updates + additions)
                fixed = {u.field.value for u in additions}
                rejected = [r for r in rejected if r["field"] not in fixed]
            except StructuredExecutionError as exc:
                repair_metric = exc.metric
            except Exception as exc:
                # Optional repair failed; original valid rows remain usable.
                repair_metric = {"structured_attempts": 1, "failed_structured_attempts": 1,
                                 "unreported_usage_attempts": 1,
                                 "structured_errors": [{"location": "repair", "type": type(exc).__name__}]}
            for key in ("structured_attempts", "failed_structured_attempts", "unreported_usage_attempts"):
                metric[key] += repair_metric.get(key, 0)
            for key in ("input_payload_chars", "instruction_chars"):
                if key in repair_metric:
                    metric[key] = metric.get(key, 0) + repair_metric[key]
            for key, value in repair_metric.get("token_usage", {}).items():
                metric["token_usage"][key] = metric["token_usage"].get(key, 0) + value
            metric["structured_errors"].extend(repair_metric.get("structured_errors", []))
        metric["context_unchanged_fields"] = list(dict.fromkeys(unchanged))
        metric["context_rejected_updates"] = rejected
        metric["elapsed_seconds"] = round(perf_counter() - started, 3)
        if rejected and not result.updates:
            metric.update(failed=True, error_type="NoValidContextUpdates")
            raise StructuredExecutionError(metric)
        return result, metric

    def synthesize(self, request):
        """Use the configured specialist provider, without a Crew or tools.

        This avoids forwarding generated research to a new provider. The
        existing configured specialist model is used (Gemini Flash in the
        hybrid setup); no additional configuration or dependency is required.
        """
        overrides = self.overrides.model_copy(update={
            "temperature": 0.2,
            "max_tokens": synthesis_token_budget(self.overrides.max_tokens),
            "timeout": min(self.overrides.timeout or 30, 30),
        })
        return synthesize_once(request, lambda: create_llm(overrides=overrides))

    def research(self, action: Capability, task_input):
        return self._research(action, task_input)

    def research_with_live_tools(self, action, task_input, shared, policy, conversation):
        return self._research(action, task_input, shared, policy, conversation)

    def _research(self, action, task_input, shared=None, policy=None, conversation=None):
        definition = get_task_definition(action)
        session = ResearchSession(definition.name, task_input.context.destination or
                                  task_input.context.origin or "trip", definition.budget(),
                                  visa_country=(task_input.context.destination_country or
                                                exact_country_name(task_input.context.destination))
                                  if action == Capability.VISA else None)
        if policy and policy.enabled:
            session.live = LiveResearchSession(session, shared, policy, action,
                                               conversation, task_input.message, narrow_exposure=True)
        session.required_research = required_research(action, task_input.pending_request or task_input.message)
        if action == Capability.HOTEL and task_input.research_scope == "hotel_activities":
            session.required_research = ("search",)
        restricted = bool(session.live and (session.live.limits or session.live.flight_schema_omitted))
        started = perf_counter()

        def execute(inp):
            agent = definition.build_agent(self.overrides, self.verbose and not restricted, self.max_iter)
            return self._execute(agent, definition.build(agent, session), inp,
                                 definition.output_model, restricted=restricted)

        # Projection affects only the serialized prompt, not the validated
        # trip context or live tool authorization.
        task_input = task_input.model_copy(update={"capability": action})
        # Mandatory exact flight queries can be executed directly within the
        # same specialist session. No extra LLM call, no extra provider credits.
        # The existing lookup validator and shared quota remain authoritative.
        if session.live and session.required_research == ("flights",):
            args = session.live.explicit_flight_arguments()
            if args is not None:
                data = session.live.flights(args)
                session.live.limits.pop("flights", None)
                task_input = task_input.model_copy(update={
                    "prefetched_research": session.model_payload("flights", data)})
        try:
            report, metric = execute(task_input)
        except Exception as exc:
            if not (task_input.prefetched_research and session.live and session.live.used):
                raise
            # Preserve the already acquired paid result for direct display even
            # if itinerary synthesis fails. Never replay the provider payload.
            report = definition.output_model()
            metric = {"stage": definition.name, "research_recovery_failed": True,
                      "token_usage": getattr(exc, "token_usage", {}),
                      "error_type": type(exc).__name__}
        outcomes = evaluate(session, session.required_research)
        missing = retryable(session, outcomes)
        metric["research_attempts"] = 1
        # Bounded recovery only for skipped, available tools. Never reset the
        # task ledger, retry a failed provider or replay restricted live content.
        if missing:
            metric["research_attempts"] = 2
            urls = sorted(session.discovered_urls)[:2] if action == Capability.VISA else []
            hint = ("The previous attempt omitted required research: "
                    + ", ".join(TOOL_NAMES[k] for k in missing)
                    + ". Use the remaining original tool budget; never retry failed or exhausted calls.")
            if urls:
                hint += " Previously discovered official URLs for extraction: " + ", ".join(urls)
            recovery_input = task_input.model_copy(update={"research_retry_hint": hint,
                "research_draft": report.model_dump_json()[:6000]})
            # Limit this second Crew to the missing tools. No unrelated or
            # duplicate provider calls, even if the agent requests them.
            session.recovery_allowed = frozenset(missing)
            try:
                corrected, recovery_metric = execute(recovery_input)
                report = corrected
                for key in ("input_payload_chars", "instruction_chars"):
                    if key in recovery_metric:
                        metric[key] = metric.get(key, 0) + recovery_metric[key]
                for key, value in recovery_metric.get("token_usage", {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        totals = metric.setdefault("token_usage", {})
                        totals[key] = totals.get(key, 0) + value
            except Exception as exc:
                metric["research_recovery_failed"] = True
                recovery_usage = getattr(exc, "token_usage", {})
                if not recovery_usage:
                    metric["research_unreported_attempts"] = 1
                for key, value in recovery_usage.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        totals = metric.setdefault("token_usage", {})
                        totals[key] = totals.get(key, 0) + value
            outcomes = evaluate(session, session.required_research)
        metric["research_requirements"] = outcomes
        metric["research_contract_status"] = ("complete" if all(v == "ok" for v in outcomes.values())
                                               and not metric.get("research_recovery_failed") else "incomplete")
        metric["elapsed_seconds"] = round(perf_counter() - started, 3)
        metric.update(session.metrics())
        if session.live:
            metric.update(session.live.metrics())
        return report, session, metric