"""A fresh CrewAI Flow for each message; the caller owns the in-memory conversation."""
from datetime import date
from dataclasses import replace
import re
from time import perf_counter
from pydantic import BaseModel, Field, ValidationError
from crewai.flow.flow import Flow, listen, router, start

from trip_planner.models.conversation import (
    Capability, ConversationState, Message, RouterInput, SpecialistInput, Finding,
    TurnDecision, TurnResult, PendingAction, RouterDecision, IntentDecision, ContextExtractionInput, CombinedTurnDecision, ContextUpdate,
)
from trip_planner.services.conversation import (
    apply_context, resolve_route, prune_evidence, validate_discovery, validate_report,
    supporting_findings, retained_hotel_names, scoped_research_report, render_discovery, render_report, report_findings, render_direct_reply, merge_retained_report,
)


from trip_planner.services.conversation_policy import (prepare_decision,
    can_continue_without_context, has_material_context_rejection, blocking_context_rejections,
    partial_context_on_block, context_clarification, can_plan_provisionally, explicit_retained_selection)
from trip_planner.services.conversation_presentation import (
    candidate_summaries, SourceFootnotes, compact_discovery, compact_report,
    retained_response, setup_acknowledgement, scoped_transport_report, flight_only_question, record_only_request,
    missing_itinerary_places, protect_itinerary_budget, retained_hotel_transport_fallback,
)
from trip_planner.services.response_synthesis import safe_request, report_anchors, strip_citations, advisor_question
from trip_planner.services.direct_lookup import DirectLookupSession, parse_lookup
from trip_planner.services.lookup_policy import validate_lookup, LookupClarification
from trip_planner.services.live_research import LiveToolPolicy
from trip_planner.services.research_contract import guidance, required_research
from trip_planner.services.budget import normalize_itinerary_costs, safe_hotel_comparison, cost_findings, assess_costs, hotel_budget_findings
from trip_planner.services.geographic_resolution import researched_origin_country


class TurnState(BaseModel):
    conversation: ConversationState = Field(default_factory=ConversationState)
    message: str = ""
    decision: TurnDecision | None = None
    actions: list[Capability] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    metrics: list[dict] = Field(default_factory=list)
    reply: str = ""
    sources: list[dict[str, str]] = Field(default_factory=list)
    routing: dict = Field(default_factory=dict)
    resumed: list[PendingAction] = Field(default_factory=list)


def _brief(text: str, limit: int = 1400) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _assistant_reference(text: str, limit: int = 650) -> str:
    """Preserve the last offer/question, not just the research introduction."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + "\n…\n" + text[-(limit-head-3):]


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
        self._prior_itinerary = conversation.reports.get("itinerary")
        self._prior_context = conversation.context.model_copy(deep=True)
        self.state.conversation = conversation.model_copy(deep=True)
        self.state.message = message

    @start()
    def understand(self):
        state = self.state.conversation
        self._prior_discoveries = list(state.discoveries)
        greeting = re.fullmatch(r"(?:hi|hello|hey|how are you|hi[, ]+how are you)[.!? ]*", self.state.message, re.I)
        if greeting:
            decision = RouterDecision(reply=("Hi! I'm doing well, thanks. What kind of trip are you thinking about?"
                if "how are you" in self.state.message.casefold()
                else "Hi! Let's plan your next trip. What do you have in mind?"))
            metric = {"stage": "understand_turn", "elapsed_seconds": 0.0, "token_usage": {}, "local_reply": True}
        else:
            decision, metric = self._runtime.interpret(RouterInput(
                context=state.context,
                recent_messages=[Message(role=m.role, text=_assistant_reference(m.text) if m.role == "assistant" else _brief(m.text, 500))
                                 for m in state.history[-4:]],
                candidate_names=[f"{c.city_or_region}, {c.country}" for c in state.discoveries],
                available_reports=list(state.reports),
                retained_hotel_names=retained_hotel_names(state),
                candidate_summaries=candidate_summaries(state.discoveries),
                last_recommended_candidate=state.last_recommended_candidate,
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
        provisional_plan = False
        if split:
            updates = []
            if combined:
                updates = intent.updates
                pre_rejected = self._intent_metric.get("context_rejected_updates", [])
                extracted = bool(intent.context_extraction_required and updates)
                if intent.context_extraction_required and not updates and pre_rejected:
                    optional_fallback = can_continue_without_context(intent, state.context, pre_rejected)
                self.state.routing["context_handled_inline"] = True
                # Referential selection is validation of explicit consent, not
                # keyword routing. The Concierge still owns the capability.
                selection = explicit_retained_selection(state, self.state.message)
                if (selection and Capability.DISCOVERY not in intent.actions
                        and intent.execution_type in {"direct_reply", "specialist"}
                        and not self._intent_metric.get("context_advisory_transport")
                        and (intent.actions or intent.context_extraction_required)):
                    candidate, quote = selection
                    # Never overwrite a conflicting location proposal.
                    destinations = [u for u in updates if u.field.value == "destination"]
                    if not destinations or all(not u.clear and u.values in (
                            [candidate.city_or_region], [f"{candidate.city_or_region}, {candidate.country}"])
                            for u in destinations):
                        if (state.context.destination != candidate.city_or_region
                                or state.context.destination_country != candidate.country):
                            updates = [u for u in updates if u.field.value != "destination"] + [
                                ContextUpdate(field="destination", values=[candidate.city_or_region], quote=quote)]
                            pre_rejected = [r for r in pre_rejected if r.get("field") != "destination"]
                            extracted = True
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
            provisional_plan = (combined and intent.context_extraction_required
                and can_plan_provisionally(intent, state.context, self.state.message,
                                            pre_rejected, updates, state.pending_actions))
            if (intent.context_extraction_required and not updates and not optional_fallback
                    and not intent.context_extraction_optional and not provisional_plan):
                self.state.routing["rejected_updates"] = pre_rejected
                self._block_context(intent, state, context_clarification(pre_rejected))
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
            provisional_plan = provisional_plan and can_plan_provisionally(
                intent, state.context, self.state.message, rejected, updates, state.pending_actions)
            if (intent.context_extraction_required and intent.actions
                    and (blocking_context_rejections(intent, state.context, rejected,
                                                     proposed_context=self.state.decision.context)
                         or (intent.context_extraction_optional
                             and not can_continue_without_context(intent, state.context, rejected, updates)))):
                # Keep independent validated facts, but block this request.
                self._block_context(intent, state, context_clarification(rejected))
                return
            applied = self.state.routing.get("applied_fields", [])
            if (combined and intent.material_context_change and not provisional_plan
                    and (not applied or (intent.actions and not has_material_context_rejection(
                        [{"field": field} for field in applied])))):
                self._block_context(intent, state, context_clarification(rejected))
                return
            if provisional_plan and (intent.material_context_change or rejected or not applied):
                self.state.routing["context_provisional_itinerary"] = True
            if intent.context_extraction_optional and rejected and not optional_fallback:
                optional_fallback = True
                self.state.routing["context_optional_fallback"] = True
                self.state.routing["context_extraction_failed"] = True
            if intent.context_extraction_required and not self.state.decision.actions and not intent.actions and (combined or not intent.replace_trip_location):
                if self.state.routing.get("applied_fields"):
                    # The acknowledgement reflects only validated changes, not
                    # the Concierge's provisional suggestions.
                    reply, question = setup_acknowledgement(
                        self.state.decision.context, applied, prior=self._prior_context,
                        message=self.state.message)
                    self.state.decision.reply = reply
                    if self.state.routing.get("rejected_updates"):
                        self.state.decision.reply += " " + context_clarification(rejected)
                        self.state.decision.follow_up_question = None
                    elif combined and not state.pending_actions:
                        # The next question must follow validated state rather
                        # than a provisional pre-validation Concierge question.
                        # The LLM still owns intent and open conversation.
                        self.state.decision.follow_up_question = (
                            question if question and not any(question.casefold() in m.text.casefold()
                                for m in state.history[-4:] if m.role == "assistant") else None)
                    elif record_only_request(self.state.message):
                        self.state.decision.follow_up_question = None
                elif rejected:
                    self.state.decision.reply = context_clarification(rejected)
                    self.state.decision.follow_up_question = None
                elif not self.state.routing.get("rejected_updates") and (
                        record_only_request(self.state.message) or not self.state.decision.follow_up_question):
                    self.state.decision.reply = "No new trip details were confirmed."
                    self.state.decision.follow_up_question = None
            if intent.replace_trip_location and not any(
                    f in self.state.routing.get("applied_fields", []) for f in
                    ("origin", "destination", "destination_country")):
                self._proposal = RouterDecision(execution_type="clarification",
                                                  reply=self.state.decision.reply)
                self.state.routing["execution_type"] = "clarification"
        self.state.routing["invalidated_reports"] = apply_context(state, self.state.decision.context)

    def _block_context(self, intent, state, reply):
        kept = []
        if self.state.decision is not None and isinstance(intent, IntentDecision):
            context, kept = partial_context_on_block(
                state.context, self.state.decision.context,
                self.state.routing.get("applied_fields", []),
                self.state.routing.get("rejected_updates", []),
                replacing_location=intent.replace_trip_location)
            if kept:
                self.state.routing["invalidated_reports"] = apply_context(state, context)
                reply = "I've saved the other confirmed details. " + reply
        self._proposal = RouterDecision(execution_type="direct_reply", reply=reply)
        self.state.decision = TurnDecision(context=state.context, reply=reply)
        self.state.resumed = []
        self.state.routing.update({"execution_type": "direct_reply",
            "context_extraction_required": True, "context_extraction_performed": bool(kept),
            "context_extraction_failed": True, "context_optional_fallback": False,
            "context_extraction_optional": intent.context_extraction_optional,
            "proposed_actions": [a.value for a in intent.actions], "requested_actions": [],
            "applied_fields": kept, "resumed_actions": []})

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
                pending.research_scope = originals[pending.action].research_scope
            elif len(self.state.decision.actions) == 1:
                pending.research_scope = getattr(proposal, "research_scope", "")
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
        if (self.state.routing.get("execution_type") == "direct_reply"
                and not self.state.questions and not self.state.routing.get("rejected_updates")
                and not self.state.routing.get("context_extraction_failed")
                and record_only_request(self.state.message)):
            question = None
        if not self.state.questions and self.state.routing.get("execution_type") != "clarification":
            question = advisor_question(question, self.state.message, self.state.conversation.history)
        self.state.reply = strip_citations(render_direct_reply(reply, question))

    def _present_research(self, draft, footnotes, *, labels=(), protected=(),
                          question=None, fallback_question=None, forbidden=(),
                          eligible=True, skip_reason="restricted_or_incomplete", fallback_draft=None):
        """One optional LLM call over only the validated web-generated draft."""
        state = self.state.conversation
        answer = fallback_draft if fallback_draft is not None else draft
        final_question = question or fallback_question
        synthesize = getattr(self._runtime, "synthesize", None)
        # Fail closed if a live lookup was attempted, even if it failed or the
        # session was not returned. Do not send any provider content again.
        eligible = (eligible and not any(e.kind not in {"search", "extract"}
                                         for e in state.evidence)
                    and not any(m.get("live_content_used") or m.get("agent_live_calls")
                                or m.get("agent_live_failures") or m.get("failed")
                                or m.get("research_contract_status") == "incomplete"
                                or any(m.get("tool_calls", {}).get(k)
                                       for k in ("maps", "route", "places", "flights", "matrix"))
                                for m in self.state.metrics))
        if callable(synthesize) and eligible and draft.strip():
            # Every anchor comes from the already rendered validated facts.
            # Do not require text from a report field omitted by that renderer.
            normalized = lambda s: " ".join(s.casefold().split())
            protected = [x for x in protected if normalized(x) in normalized(draft)]
            request = safe_request(state, self.state.message, draft, labels, protected,
                                   required_question=question or "", forbidden=forbidden)
            try:
                result, metric = synthesize(request)
            except Exception:
                result, metric = None, {"stage":"chat_synthesis", "synthesis_status":"fallback",
                    "synthesis_reason":"provider_error", "synthesis_attempts":1,
                    "unreported_usage_attempts":1, "token_usage":{}}
            self.state.metrics.append(metric)
            self.state.routing["synthesis_status"] = metric.get("synthesis_status", "fallback")
            if result is not None:
                answer, proposed_question = result
                final_question = question or proposed_question
        else:
            self.state.routing["synthesis_status"] = "skipped"
            if callable(synthesize):
                self.state.metrics.append({"stage":"chat_synthesis", "synthesis_status":"skipped",
                    "synthesis_reason":skip_reason, "synthesis_attempts":0, "token_usage":{},
                    "elapsed_seconds":0.0})
        self.state.sources = footnotes.source_items()
        if not question:
            final_question = advisor_question(final_question, self.state.message, state.history)
        return "\n\n".join(x for x in (strip_citations(answer), final_question) if x)

    @listen("specialist_research")
    def research(self):
        state = self.state.conversation
        footnotes = SourceFootnotes()
        footnotes.add_evidence(state.evidence)
        retained = retained_response(self._proposal, state, self._prior_context,
                                     self.state.routing, footnotes, message=self.state.message)
        if retained is not None:
            reply, reused = retained
            if self.state.actions != list(self._proposal.actions):
                reply, reused = "I could not resolve the earlier research request safely.", False
            self.state.routing.update(retained_view=self._proposal.retained_view,
                                      research_reused=reused)
            if reused:
                self.state.metrics.append({
                    "stage": f"chat_{self.state.actions[0].value}",
                    "elapsed_seconds": 0.0, "research_reused": True,
                    "research_attempts": 0, "token_usage": {}, "tool_calls": {},
                })
            else:
                self.state.actions = []
                self.state.routing["accepted_actions"] = []
                self.state.routing["execution_type"] = "clarification"
            if reused:
                labels, protected, forbidden = [], [], []
                fallback_draft = None
                if self._proposal.retained_view == "recommend_one":
                    labels = [self._proposal.selected_candidate]
                    protected = ["This is a preference-based recommendation, not a confirmed match to every constraint. Availability and total cost still need checking."]
                    for c in state.discoveries:
                        candidate = f"{c.city_or_region}, {c.country}"
                        if candidate.casefold() == self._proposal.selected_candidate.casefold():
                            continue
                        forbidden.extend(x for x in (candidate, c.city_or_region, c.country)
                                         if x.casefold() not in reply.casefold())
                elif self._proposal.retained_view == "compare":
                    labels = [f"{c.city_or_region}, {c.country}" for c in state.discoveries
                              if f"{c.city_or_region}, {c.country}" in reply]
                    protected = ["These are provisional options; exact availability and total trip cost are not confirmed."]
                elif self._proposal.retained_view == "recap":
                    retained_report = state.reports[self.state.actions[0].value]
                    if self.state.actions[0] == Capability.ITINERARY:
                        from trip_planner.services.structured_output import explicit_final_recap
                        if explicit_final_recap(self.state.message):
                            retained_report = normalize_itinerary_costs(retained_report, state.context)
                    labels, protected = report_anchors(retained_report)
                    protected.append("Here is the earlier research, not a fresh lookup.")
                    if self.state.actions[0] == Capability.HOTEL:
                        fallback_draft = retained_hotel_transport_fallback(
                            retained_report, state.context, self.state.message)
                # Keep specific unresolved journey facts; do not let synthesis
                # convert a provisional recommendation to confirmed feasibility.
                protected += re.findall(r"Still to verify: [^\n]+?\.(?= |\n|$)", reply)
                self.state.reply = self._present_research(reply, footnotes, labels=labels,
                                                          protected=protected, forbidden=forbidden,
                                                          fallback_draft=fallback_draft)
                if self._proposal.retained_view == "recommend_one":
                    state.last_recommended_candidate = self._proposal.selected_candidate
                    self._new_recommendation = True
            else:
                self.state.reply = reply
            return
        sections = []
        advisory = self.state.routing.get("context_advisory_transport", False)
        if advisory:
            sections.append("I have kept your confirmed trip details unchanged. I can research the current transportation question; live flight searches are not enabled for this turn.")
        if self.state.routing.get("context_optional_fallback"):
            if self.state.routing.get("context_handled_inline"):
                sections.append("I could not save the optional preference. I can still use it in this request; live flight lookups are skipped on this turn.")
            else:
                sections.append("I could not save the optional preference. I can still research your current request; live Maps and flight lookups are skipped on this turn.")
        provisional = self.state.routing.get("context_provisional_itinerary", False)
        if provisional:
            sections.append("I can suggest a provisional itinerary using your confirmed trip details. Flight timings and new trip changes are not confirmed.")
        revision = (Capability.ITINERARY in self.state.actions and bool(re.search(
            r"\b(?:this|previous|existing) itinerary\b", self.state.message, re.I)))
        prior_days = []
        if revision:
            compatible = (self._prior_context.model_dump(exclude={"itinerary_pace"})
                          == state.context.model_dump(exclude={"itinerary_pace"}))
            if compatible and self._prior_itinerary is not None:
                prior_days = getattr(self._prior_itinerary, "days", [])
            if not prior_days:
                sections.append("There is no compatible retained itinerary to revise, so here is a fresh proposal using your latest preferences.")
        questions = list(self.state.questions)
        # Keep mandatory Flow questions separate from optional model follow-ups.
        fallback_question = None
        labels, protected = [], list(sections)
        live_used = False
        successful_web_sections = 0
        incomplete = False
        deterministic_cost_response = False
        for action in self.state.actions:
            scope = getattr(self._proposal, "research_scope", "") or next(
                (p.research_scope for p in self.state.resumed if p.action == action), "")
            if len(self.state.actions) != 1 or (action, scope) not in {
                    (Capability.HOTEL, "hotel_compare"), (Capability.ITINERARY, "budget_estimate")}:
                scope = ""
            names = retained_hotel_names(state) if scope == "hotel_compare" else []
            if scope:
                self.state.routing["research_scope"] = scope
            if scope == "hotel_compare" and not names:
                sections.append("I don't have a compatible retained hotel shortlist. Which properties would you like me to compare?")
                incomplete = True
                continue
            previous = [] if advisory else supporting_findings(state, action, research_scope=scope)
            if action == Capability.ITINERARY and prior_days and not advisory:
                previous += [Finding(title=f"Previous plan (reference only): day {day.day}",
                    detail=_brief(day.title + ": " + "; ".join(day.activities)
                                  + ("; " + day.transport_notes if day.transport_notes else ""), 650))
                    for day in prior_days[:5]]
            try:
                task_input = SpecialistInput(
                    context=state.context, message=self.state.message,
                    pending_request=next((p.request for p in self.state.resumed if p.action == action), None),
                    previous_findings=previous,
                    research_scope=scope,
                    retained_hotel_names=names,
                    prior_candidates=[f"{c.city_or_region}, {c.country}" for c in self._prior_discoveries]
                        if action == Capability.DISCOVERY else [],
                    compare_previous_candidates=bool(action == Capability.DISCOVERY
                        and getattr(self._proposal, "compare_previous_candidates", False)),
                    candidate_limit=self.state.decision.candidate_limit,
                )
                if task_input.compare_previous_candidates and not task_input.prior_candidates:
                    sections.append("I don't have a retained shortlist to compare. Please name the options you want compared.")
                    incomplete = True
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
                if provisional or (scope and not set(required_research(
                        action, task_input.pending_request or task_input.message)) & {"flights", "places", "route"}):
                    # No discretionary paid lookup for a rough estimate or comparison.
                    # A specifically requested live lookup keeps its existing authorization/contract.
                    policy = LiveToolPolicy()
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
                    incomplete = True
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
                if not transient:
                    footnotes.add_evidence(session.evidence.values())
                if action == Capability.DISCOVERY:
                    # Only explicitly qualified origin geography from this web
                    # discovery; never infer country from candidate destinations.
                    if not transient and not advisory and not task_input.compare_previous_candidates and not state.reports:
                        country, refs = researched_origin_country(state.context, session)
                        if country:
                            state.context.origin_country = country
                            state.origin_country_evidence_ids = refs
                            self.state.routing["origin_country_researched"] = True
                            metric["origin_country_researched"] = True
                            footnotes.cite(refs)
                    report = validate_discovery(report, state.context, session,
                                                self.state.decision.candidate_limit,
                                                comparison_candidates=self._prior_discoveries
                                                    if task_input.compare_previous_candidates else None)
                    rendered = (render_discovery(report, state.context, comparison=task_input.compare_previous_candidates)
                                if transient else compact_discovery(report, state.context, footnotes,
                                comparison=task_input.compare_previous_candidates))
                    if transient:
                        if not task_input.compare_previous_candidates:
                            state.discoveries = []
                    else:
                        # A comparison must not erase the original shortlist.
                        if not task_input.compare_previous_candidates:
                            state.discoveries = report.candidates
                else:
                    prior_ids = {key for f in previous for key in f.evidence_ids}
                    report = validate_report(report, session, prior_ids, ctx=state.context)
                    validated_report = report
                    report = scoped_research_report(report, scope, names)
                    if scope == "hotel_compare" and state.context.constraints.total_budget:
                        # Scope validation above is still mandatory. Rebuild the
                        # cost comparison using typed validated prices, not prose.
                        prior_hotels = state.reports["hotel"].hotels
                        comparison = safe_hotel_comparison(validated_report, prior_hotels, state.context)
                        report = report.model_copy(update={"findings": comparison.findings})
                    if action == Capability.ITINERARY and hasattr(report, "cost_items"):
                        report = normalize_itinerary_costs(report, state.context,
                                                           budget_only=scope == "budget_estimate")
                        if scope == "budget_estimate" or getattr(report, "cost_items", None):
                            assessment = assess_costs(report.cost_items, state.context.constraints.total_budget)
                            metric["budget_assessment"] = assessment.status if assessment else "unknown"
                            metric["budget_estimate_complete"] = bool(assessment and assessment.complete)
                    if scope == "budget_estimate" or (scope == "hotel_compare" and state.context.constraints.total_budget):
                        deterministic_cost_response = True
                    if scope:
                        metric["research_scope"] = scope
                        metric["retained_report_preserved"] = True
                    if action == Capability.ITINERARY and not scope and getattr(report, "days", []):
                        prior_by_title = {f.title.casefold().strip(): f for f in previous}
                        def repeated(finding):
                            prior = prior_by_title.get(finding.title.casefold().strip())
                            return prior is not None and (
                                finding.detail.strip() == prior.detail.strip()
                                or bool(finding.evidence_ids and set(finding.evidence_ids) <= set(prior.evidence_ids))
                            )
                        report.findings = [f for f in report.findings if not repeated(f)]
                        if state.reports.get("visa") and not re.search(r"\b(?:visa|entry requirements|immigration)\b", self.state.message, re.I):
                            report.findings = [f for f in report.findings if not re.search(
                                r"\b(?:visa|entry requirements|visa-free|immigration)\b", f.title, re.I)]
                    if action == Capability.ITINERARY and not transient and not scope:
                        missing = missing_itinerary_places(report, state.context.places_of_interest,
                            require_days=bool(revision and prior_days) or bool(re.search(r"\bitinerary\b", self.state.message, re.I)))
                        if missing:
                            incomplete = True
                            if revision and prior_days:
                                state.reports["itinerary"] = self._prior_itinerary
                            sections.append("The proposed plan omitted " + ", ".join(missing)
                                + ". I have not substituted other destinations for the places you requested. "
                                "Would you prefer to keep those stops or replace them to reduce travel?")
                            continue
                        report = protect_itinerary_budget(report, state.context)
                    # Preserve full typed research in state, not in unrelated response
                    # sections. Restricted live output keeps its existing pathway.
                    display_report = scoped_transport_report(report, self.state.message)
                    rendered = (render_report(action, report) if transient
                                else compact_report(action, display_report, footnotes,
                                    flight_only=action == Capability.TRANSPORT and flight_only_question(self.state.message),
                                    context=state.context, message=self.state.message))
                    if scope:
                        rendered = rendered.replace("**Where to stay**", "**Comparing your shortlisted stays**", 1) if scope == "hotel_compare" else rendered.replace("**Suggested itinerary**", "**Estimated trip cost**", 1)
                    if transient and not advisory and not scope:
                        state.reports.pop(action.value, None)
                    elif not transient and not advisory and not scope:
                        state.reports[action.value] = merge_retained_report(state.reports.get(action.value), report)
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
                sections.append(rendered)
                if not transient:
                    result_labels, result_protected = report_anchors(report if action == Capability.DISCOVERY else display_report)
                    labels.extend(result_labels)
                    if action == Capability.HOTEL and not scope and state.context.constraints.total_budget:
                        result_protected.extend(hotel_budget_findings([h], state.context)[0].detail
                            for h in getattr(report, "hotels", []) if h.estimated_nightly_price is not None and h.price_basis)
                    if action == Capability.ITINERARY and not scope:
                        result_protected.extend(state.context.places_of_interest)
                        if getattr(report, "cost_items", None):
                            result_protected.extend(f.detail for f in cost_findings(report.cost_items, state.context))
                    if scope:
                        result_protected.extend(report.limitations)
                        # Preserve scoped decision facts through synthesis.
                        result_protected.extend(f.detail for f in report.findings)
                    protected.extend(result_protected)
                    protected.extend(re.findall(r"Still to verify: [^\n]+?\.(?= |\n|$)", rendered))
                    if ((action == Capability.DISCOVERY and report.candidates)
                            or (action != Capability.DISCOVERY and report_findings(report))):
                        successful_web_sections += 1
                if (action == Capability.DISCOVERY and len(self.state.actions) == 1
                        and not transient and not advisory and not state.context.destination
                        and not task_input.compare_previous_candidates and report.candidates
                        and isinstance(self._intent, CombinedTurnDecision)):
                    fallback_question = ("Which option would you like to explore further?"
                                         if len(report.candidates) > 1 else
                                         "Would you like to explore this destination further?")
                # Specialists can describe limitations, but cannot schedule
                # speculative work or inject another unsolicited question.
            except Exception as exc:
                incomplete = True
                self.state.metrics.append({"stage": f"chat_{action.value}", "failed": True,
                                           "error_type": type(exc).__name__})
                sections.append(f"I couldn't complete {action.value} research on this turn. "
                                "You can retry or ask a narrower question.")
        question = next(iter(questions), None)
        draft = "\n\n".join(sections)
        if live_used:
            # Exactly the existing provider display/attribution/retention path.
            # No synthesis call, even for a mixed web + live turn.
            self._display_reply = "\n\n".join(x for x in (draft, footnotes.footer(), question) if x)
            self.state.routing["specialist_live_lookup"] = True
            self.state.routing["response_mode_applied"] = "llm_synthesis"
            self.state.routing["synthesis_status"] = "skipped"
            self.state.reply = "Live specialist results were displayed; provider content is not retained."
        else:
            self.state.reply = self._present_research(
                draft, footnotes, labels=labels, protected=protected, question=question,
                fallback_question=fallback_question,
                eligible=bool(successful_web_sections and not incomplete and not advisory
                              and not self.state.routing.get("context_extraction_failed")
                              and not deterministic_cost_response),
                skip_reason="deterministic_budget" if deterministic_cost_response else "restricted_or_incomplete",
            )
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
        if not getattr(flow, "_new_recommendation", False):
            self.state.last_recommended_candidate = None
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
        return TurnResult(reply=flow._display_reply or flow.state.reply, sources=flow.state.sources, actions=flow.state.actions,
                          routing=flow.state.routing, metrics=flow.state.metrics + [{
                              "stage": "turn", "elapsed_seconds": round(perf_counter() - started, 3),
                          }])