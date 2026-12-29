"""A fresh CrewAI Flow for each message; the caller owns the in-memory conversation."""
from datetime import date
from dataclasses import replace
import re
from time import perf_counter
from pydantic import BaseModel, Field, ValidationError
from crewai.flow.flow import Flow, listen, router, start

from trip_planner.models.conversation import (
    Capability, ConversationState, Message, RouterInput, SpecialistInput,
    TurnDecision, TurnResult, PendingAction, RouterDecision, IntentDecision, ContextExtractionInput, CombinedTurnDecision,
)
from trip_planner.services.conversation import (
    apply_context, resolve_route, prune_evidence, validate_discovery, validate_report,
    supporting_findings, render_discovery, render_report, report_findings, render_direct_reply,
)


from trip_planner.services.conversation_policy import (prepare_decision,
    can_continue_without_context, has_material_context_rejection, blocking_context_rejections)
from trip_planner.services.direct_lookup import DirectLookupSession, parse_lookup
from trip_planner.services.lookup_policy import validate_lookup, LookupClarification
from trip_planner.services.live_research import LiveToolPolicy
from trip_planner.services.research_contract import guidance


class TurnState(BaseModel):
    conversation: ConversationState = Field(default_factory=ConversationState)
    message: str = ""
    decision: TurnDecision | None = None
    actions: list[Capability] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    metrics: list[dict] = Field(default_factory=list)
    reply: str = ""
    routing: dict = Field(default_factory=dict)
    resumed: list[PendingAction] = Field(default_factory=list)


def _brief(text: str, limit: int = 1400) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _source_lines(conversation: ConversationState, used_ids: set[str]) -> list[str]:
    lines = []
    for evidence in conversation.evidence:
        if evidence.evidence_id not in used_ids:
            continue
        source = evidence.url or evidence.attribution or evidence.provider
        lines.append(f"- {evidence.evidence_id}: {source}")
    return lines


class ConversationFlow(Flow[TurnState]):
    def __init__(self, runtime, conversation: ConversationState, message: str,
                 current_date: date | None = None, available_live_tools: list[str] | None = None,
                 live_policy: LiveToolPolicy | None = None, shared_lookups=None):
        super().__init__()
        self._runtime = runtime
        self._today = current_date or date.today()
        self._available_live_tools = available_live_tools or []
        self._proposal = None
        self._intent = None
        self._selected_lookup = None
        self._live_policy = live_policy or LiveToolPolicy()
        self._shared_lookups = shared_lookups
        self._display_reply = None
        self._prior_discoveries = []
        self.state.conversation = conversation.model_copy(deep=True)
        self.state.message = message

    @start()
    def understand(self):
        state = self.state.conversation
        self._prior_discoveries = list(state.discoveries)
        greeting = re.fullmatch(r"(?:hi|hello|hey|how are you|hi[, ]+how are you)[.!? ]*", self.state.message, re.I)
        if greeting:
            decision = RouterDecision(reply="Hello! How can I help with your travel plans?")
            metric = {"stage": "understand_turn", "elapsed_seconds": 0.0, "token_usage": {}, "local_reply": True}
        else:
            decision, metric = self._runtime.interpret(RouterInput(
                context=state.context,
                recent_messages=[Message(role=m.role, text=_brief(m.text, 250 if m.role == "assistant" else 500))
                                 for m in state.history[-4:]],
                candidate_names=[f"{c.city_or_region}, {c.country}" for c in state.discoveries],
                available_reports=list(state.reports),
                message=self.state.message,
                current_date=self._today,
                pending_actions=state.pending_actions,
                available_live_tools=self._available_live_tools,
            ))
        self._intent = decision
        self._intent_metric = metric
        self.state.metrics.append(metric)

    @listen(understand)
    def extract_context(self):
        """Validate the inline delta. Only older split runtimes invoke an extractor."""
        state = self.state.conversation
        intent = self._intent
        split = isinstance(intent, IntentDecision)
        combined = isinstance(intent, CombinedTurnDecision)
        extracted = False
        pre_rejected = []
        optional_fallback = False
        if split:
            updates = []
            if combined:
                updates = intent.updates
                pre_rejected = self._intent_metric.get("context_rejected_updates", [])
                extracted = bool(intent.context_extraction_required and updates)
                if intent.context_extraction_required and not updates and pre_rejected:
                    optional_fallback = can_continue_without_context(intent, state.context, pre_rejected)
                self.state.routing["context_handled_inline"] = True
            elif intent.context_extraction_required:
                try:
                    result, metric = self._runtime.extract_context(ContextExtractionInput(
                        context=state.context,
                        message=self.state.message,
                        current_date=self._today,
                        candidate_names=[f"{c.city_or_region}, {c.country}" for c in state.discoveries],
                        pending_fields=[p.required_field for p in state.pending_actions],
                        capabilities=intent.actions,
                        replace_trip_location=intent.replace_trip_location,
                    ))
                    self.state.metrics.append(metric)
                    updates = result.updates
                    pre_rejected = metric.get("context_rejected_updates", [])
                    extracted = True
                except Exception as exc:
                    metric = getattr(exc, "metric", {"stage": "extract_context", "failed": True,
                                                     "error_type": type(exc).__name__})
                    self.state.metrics.append(metric)
                    pre_rejected = metric.get("context_rejected_updates", [])
                    if can_continue_without_context(intent, state.context, pre_rejected):
                        optional_fallback = True
                        # Keep the failed attempt visible, but do not cancel a
                        # safe request just because a soft preference wasn't saved.
                    else:
                        self._block_context(intent, state, "I couldn't confirm the new trip details. Please clarify them.")
                        return
            if (intent.context_extraction_required and not updates and not optional_fallback
                    and not intent.context_extraction_optional):
                self._block_context(intent, state, "I couldn't confirm any new trip details. Please clarify them.")
                return
            self._proposal = RouterDecision(
                **intent.model_dump(exclude={"context_extraction_required", "context_extraction_optional", "replace_trip_location",
                    "material_context_change", "updates"}),
                updates=updates)
        else:
            # Preserve compatibility for earlier fake runtimes and tests; the
            # production runtime uses CombinedTurnDecision.
            self._proposal = intent
        self.state.decision, self.state.resumed, self.state.routing = prepare_decision(
            state, self._proposal, self.state.message, self._today,
            split=split, replace_trip_location=bool(split and intent.replace_trip_location),
            pre_rejected=pre_rejected)
        if split:
            self.state.routing.update({
                "execution_type": intent.execution_type,
                "context_handled_inline": combined,
                "context_advisory_transport": bool(combined and self._intent_metric.get("context_advisory_transport")),
                "context_extraction_required": intent.context_extraction_required,
                "context_extraction_performed": extracted,
                "context_extraction_optional": intent.context_extraction_optional,
                "context_extraction_failed": optional_fallback,
                "context_optional_fallback": optional_fallback,
                "replace_trip_location": intent.replace_trip_location,
            })
            rejected = self.state.routing.get("rejected_updates", [])
            if (intent.context_extraction_required and intent.actions
                    and (blocking_context_rejections(intent, state.context, rejected,
                                                     proposed_context=self.state.decision.context)
                         or (intent.context_extraction_optional
                             and not can_continue_without_context(intent, state.context, rejected, updates)))):
                # Do not publish a partial material change or dispatch paid
                # research until the rejected facts are resolved.
                self._block_context(intent, state,
                    "Some required trip details could not be confirmed. Please clarify them.")
                return
            applied = self.state.routing.get("applied_fields", [])
            if (combined and intent.material_context_change
                    and (not applied or (intent.actions and not has_material_context_rejection(
                        [{"field": field} for field in applied])))):
                self._block_context(intent, state, "I couldn't confirm the required trip change. Please clarify it.")
                return
            if intent.context_extraction_optional and rejected and not optional_fallback:
                optional_fallback = True
                self.state.routing["context_optional_fallback"] = True
                self.state.routing["context_extraction_failed"] = True
            if intent.context_extraction_required and not intent.replace_trip_location and not self.state.decision.actions and not intent.actions:
                if self.state.routing.get("applied_fields"):
                    # The acknowledgement reflects only validated changes, not
                    # the Concierge's provisional suggestions.
                    self.state.decision.reply = "I've updated the confirmed trip details."
                    if self.state.routing.get("rejected_updates"):
                        self.state.decision.reply += " Some proposed details could not be confirmed."
                elif not self.state.routing.get("rejected_updates") and not self.state.decision.follow_up_question:
                    self.state.decision.reply = "No new trip details were confirmed."
            if intent.replace_trip_location and not any(
                    f in self.state.routing.get("applied_fields", []) for f in
                    ("origin", "destination", "destination_country")):
                self._proposal = RouterDecision(execution_type="clarification",
                                                  reply=self.state.decision.reply)
                self.state.routing["execution_type"] = "clarification"
        self.state.routing["invalidated_reports"] = apply_context(state, self.state.decision.context)

    def _block_context(self, intent, state, reply):
        self._proposal = RouterDecision(execution_type="direct_reply", reply=reply)
        self.state.decision = TurnDecision(context=state.context, reply=reply)
        self.state.resumed = []
        self.state.routing.update({"execution_type": "direct_reply",
            "context_extraction_required": True, "context_extraction_performed": False,
            "context_extraction_failed": True, "context_optional_fallback": False,
            "context_extraction_optional": intent.context_extraction_optional,
            "proposed_actions": [a.value for a in intent.actions], "requested_actions": [],
            "applied_fields": [], "resumed_actions": []})

    @router(extract_context)
    def route_turn(self):
        conversation = self.state.conversation
        proposal = self._proposal
        if proposal and proposal.execution_type == "tool":
            self.state.routing["execution_type"] = "tool"
            try:
                self._selected_lookup = validate_lookup(proposal, conversation, self.state.message,
                                                       self._available_live_tools)
            except LookupClarification as exc:
                self.state.routing["execution_type"] = "clarification"
                self.state.routing["lookup_rejected"] = True
                self.state.questions = [str(exc)]
                self.state.actions = []
                return "direct_reply"
            self.state.actions = [self._selected_lookup.action]
            # A new explicit lookup replaces stale specialist pending work.
            conversation.pending_actions = []
            self.state.routing.update({"accepted_actions": [self._selected_lookup.action.value],
                                       "direct_lookup": self._selected_lookup.kind,
                                       "response_mode_requested": proposal.response_mode or "direct_render",
                                       "response_mode_applied": "direct_render",
                                       "llm_bypassed": False})
            return "live_lookup_ready"
        self.state.actions, blocked = resolve_route(self.state.decision, self.state.message)
        originals = {p.action: p for p in self.state.resumed}
        for pending in blocked:
            if pending.action in originals:
                pending.request = originals[pending.action].request
        # A new request replaces pending intent. A purely conversational turn
        # does not execute a pending task or automatically cancel it.
        if self.state.resumed:
            handled = {p.action for p in self.state.resumed}
            remaining = [p for p in conversation.pending_actions if p.action not in handled]
            conversation.pending_actions = blocked + remaining
        elif self.state.decision.actions:
            conversation.pending_actions = blocked
        elif self.state.message.strip().lower() in {"cancel", "never mind", "forget it", "stop"}:
            conversation.pending_actions = []
        self.state.questions = list(dict.fromkeys(p.question for p in blocked))
        self.state.routing.update({
            "accepted_actions": [a.value for a in self.state.actions],
            "blocked": [{"action": p.action.value, "field": p.required_field} for p in blocked],
            "pending_actions": [p.action.value for p in conversation.pending_actions],
        })
        return "specialist_research" if self.state.actions else "direct_reply"

    @listen("live_lookup_ready")
    def prepare_live_lookup(self):
        # Do not execute the provider inside Flow state/events. The caller
        # dispatches the validated request once the Flow has finished.
        self.state.reply = "Live lookup ready."

    @listen("direct_reply")
    def respond_directly(self):
        decision = self.state.decision
        # If a required field is missing, do not present speculative conclusions.
        reply = decision.reply if not self.state.questions else ""
        question = next(iter(self.state.questions), decision.follow_up_question)
        self.state.reply = render_direct_reply(reply, question)

    @listen("specialist_research")
    def research(self):
        state = self.state.conversation
        sections = []
        advisory = self.state.routing.get("context_advisory_transport", False)
        if advisory:
            sections.append("I have kept your confirmed trip details unchanged. I can research the current transportation question; live flight searches are not enabled for this turn.")
        if self.state.routing.get("context_optional_fallback"):
            if self.state.routing.get("context_handled_inline"):
                sections.append("I could not save the optional preference. I can still use it in this request; live flight lookups are skipped on this turn.")
            else:
                sections.append("I could not save the optional preference. I can still research your current request; live Maps and flight lookups are skipped on this turn.")
        used_ids = set()
        questions = list(self.state.questions)
        live_used = False
        for action in self.state.actions:
            previous = [] if advisory else supporting_findings(state, action)
            try:
                task_input = SpecialistInput(
                    context=state.context, message=self.state.message,
                    pending_request=next((p.request for p in self.state.resumed if p.action == action), None),
                    previous_findings=previous,
                    prior_candidates=[f"{c.city_or_region}, {c.country}" for c in self._prior_discoveries]
                        if action == Capability.DISCOVERY else [],
                    compare_previous_candidates=bool(action == Capability.DISCOVERY
                        and getattr(self._proposal, "compare_previous_candidates", False)),
                    candidate_limit=self.state.decision.candidate_limit,
                )
                if task_input.compare_previous_candidates and not task_input.prior_candidates:
                    sections.append("I don't have a retained shortlist to compare. Please name the options you want compared.")
                    continue
                policy = self._live_policy
                if advisory:
                    policy = replace(policy, flights=False, current_message_routes_only=True)
                if self.state.routing.get("context_optional_fallback"):
                    # Only known soft preference failures reach this branch.
                    # Maps may still research public scope; flight lookups are
                    # disabled on a degraded combined turn.
                    policy = (replace(policy, flights=False)
                              if self.state.routing.get("context_handled_inline") else LiveToolPolicy())
                if policy.enabled and self._shared_lookups is not None:
                    report, session, metric = self._runtime.research_with_live_tools(
                        action, task_input, self._shared_lookups, policy, state)
                else:
                    report, session, metric = self._runtime.research(action, task_input)
                self.state.metrics.append(metric)
                live = getattr(session, "live", None)
                transient = bool(live and live.used)
                live_used = live_used or transient
                if metric.get("research_contract_status") == "incomplete":
                    # A generated report is not a verified result. Do not expose
                    # or retain unsupported claims from an incomplete contract.
                    text = "I couldn't complete the requested research. " + guidance(metric.get("research_requirements", {}))
                    if metric.get("research_recovery_failed"):
                        text += " The bounded recovery did not produce a usable report."
                    text += " Please retry or ask for a narrower lookup."
                    if transient:
                        text = live.display(text)
                    sections.append(text)
                    continue
                if not transient and not advisory:
                    state.evidence.extend(session.evidence.values())
                if action == Capability.DISCOVERY:
                    report = validate_discovery(report, state.context, session,
                                                self.state.decision.candidate_limit,
                                                comparison_candidates=self._prior_discoveries
                                                    if task_input.compare_previous_candidates else None)
                    rendered = render_discovery(report, state.context, comparison=task_input.compare_previous_candidates)
                    if transient:
                        if not task_input.compare_previous_candidates:
                            state.discoveries = []
                    else:
                        # A comparison must not erase the original shortlist.
                        if not task_input.compare_previous_candidates:
                            state.discoveries = report.candidates
                        for c in report.candidates:
                            used_ids.update(c.evidence_ids)
                else:
                    prior_ids = {key for f in previous for key in f.evidence_ids}
                    report = validate_report(report, session, prior_ids, ctx=state.context)
                    if action == Capability.ITINERARY and getattr(report, "days", []):
                        prior_by_title = {f.title.casefold().strip(): f for f in previous}
                        def repeated(finding):
                            prior = prior_by_title.get(finding.title.casefold().strip())
                            return prior is not None and (
                                finding.detail.strip() == prior.detail.strip()
                                or bool(finding.evidence_ids and set(finding.evidence_ids) <= set(prior.evidence_ids))
                            )
                        report.findings = [f for f in report.findings if not repeated(f)]
                    rendered = render_report(action, report)
                    if transient and not advisory:
                        state.reports.pop(action.value, None)
                    elif not transient and not advisory:
                        state.reports[action.value] = report
                        for finding in report_findings(report):
                            used_ids.update(finding.evidence_ids)
                if transient:
                    # Append all current provider sources (and web sources) directly
                    # after the complete grounded section. Never feed it to another Crew.
                    for evidence in session.evidence.values():
                        if evidence.kind in {"search", "extract"} and evidence.url:
                            live.sources.append(f"- [{evidence.evidence_id}] {evidence.url}")
                    cited_prior = {key for f in report_findings(report) for key in f.evidence_ids} if action != Capability.DISCOVERY else set()
                    for evidence in state.evidence:
                        if evidence.evidence_id in cited_prior and evidence.url:
                            live.sources.append(f"- [{evidence.evidence_id}] {evidence.url}")
                    rendered = live.display(rendered)
                elif advisory:
                    # Keep ambiguous-turn research out of future confirmed findings.
                    refs = [f"- {e.evidence_id}: {e.url}" for e in session.evidence.values() if e.url]
                    if refs:
                        rendered += "\n\nSources retrieved:\n" + "\n".join(refs)
                sections.append(rendered)
                # Specialists can describe limitations, but cannot schedule
                # speculative work or inject another unsolicited question.
            except Exception as exc:
                self.state.metrics.append({"stage": f"chat_{action.value}", "failed": True,
                                           "error_type": type(exc).__name__})
                sections.append(f"I couldn't complete {action.value} research on this turn. "
                                "You can retry or ask a narrower question.")
        sources = _source_lines(state, used_ids)
        if sources:
            sections.append("Sources retrieved (not independent verification):\n" + "\n".join(sources))
        question = next(iter(questions), None)
        if question:
            sections.append(question)
        reply = "\n\n".join(sections)
        if live_used:
            self._display_reply = reply
            self.state.routing["specialist_live_lookup"] = True
            self.state.routing["response_mode_applied"] = "llm_synthesis"
            self.state.reply = "Live specialist results were displayed; provider content is not retained."
        else:
            self.state.reply = reply
        prune_evidence(state)


class TripConversation:
    """One in-memory session. No global state, persistence or user database."""
    def __init__(self, runtime, current_date: date | None = None,
                 direct_lookups: DirectLookupSession | None = None,
                 live_policy: LiveToolPolicy | None = None):
        self.runtime = runtime
        self.direct_lookups = direct_lookups or DirectLookupSession()
        self.enable_concierge_tools = True
        self.live_policy = live_policy or LiveToolPolicy()
        self.current_date = current_date
        self.state = ConversationState()

    def reset(self):
        self.state = ConversationState()

    def ask(self, message: str) -> TurnResult:
        if not message.strip():
            raise ValueError("Message must not be empty")
        started = perf_counter()
        # Direct provider output is outside CrewAI; permitted specialist grounding is turn-local.
        try:
            # Only explicit developer/debug commands bypass the Concierge.
            lookup = parse_lookup(message) if message.strip().startswith("/") else None
        except (ValueError, ValidationError):
            return TurnResult(reply="Invalid live lookup. Use /lookup-help for examples.",
                              metrics=[{"stage": "turn", "elapsed_seconds": 0.0}])
        if lookup is not None:
            reply, metric = self.direct_lookups.execute(lookup)
            return TurnResult(reply=reply, actions=[lookup.action],
                              routing={"direct_lookup": lookup.kind, "llm_bypassed": True},
                              metrics=[metric, {"stage": "turn", "elapsed_seconds": round(perf_counter() - started, 3)}])
        flow = ConversationFlow(self.runtime, self.state, message.strip(), self.current_date,
                                self.direct_lookups.available_tools() if self.enable_concierge_tools else [],
                                self.live_policy, self.direct_lookups)
        flow.kickoff()
        if not flow.state.reply:
            raise RuntimeError("Conversation flow did not produce a response")
        self.state = flow.state.conversation
        if flow._selected_lookup is not None:
            reply, metric = self.direct_lookups.execute(flow._selected_lookup)
            # Retain the user-provided request/validated context, not the
            # provider response. No later LLM sees the direct lookup results.
            self.state.history.extend([Message(role="user", text=message),
                Message(role="assistant", text="A live lookup was attempted; results are displayed separately and not retained.")])
            self.state.history = self.state.history[-12:]
            if flow.state.routing.get("response_mode_requested") == "llm_synthesis":
                reply = "Live results below. Automated synthesis is not enabled for this provider.\n\n" + reply
            return TurnResult(reply=reply, actions=flow.state.actions, routing=flow.state.routing,
                              metrics=flow.state.metrics + [metric, {"stage": "turn",
                                  "elapsed_seconds": round(perf_counter() - started, 3)}])
        self.state.history.extend([Message(role="user", text=message),
                                   Message(role="assistant", text=flow.state.reply)])
        self.state.history = self.state.history[-12:]
        return TurnResult(reply=flow._display_reply or flow.state.reply, actions=flow.state.actions,
                          routing=flow.state.routing, metrics=flow.state.metrics + [{
                              "stage": "turn", "elapsed_seconds": round(perf_counter() - started, 3),
                          }])