"""A fresh CrewAI Flow for each message; the caller owns the in-memory conversation."""
from datetime import date
import re
from time import perf_counter
from pydantic import BaseModel, Field
from crewai.flow.flow import Flow, listen, router, start

from trip_planner.models.conversation import (
    Capability, ConversationState, Message, RouterInput, SpecialistInput,
    TurnDecision, TurnResult, PendingAction, RouterDecision,
)
from trip_planner.services.conversation import (
    apply_context, resolve_route, prune_evidence, validate_discovery, validate_report,
    supporting_findings, render_discovery, render_report, report_findings,
)


from trip_planner.services.conversation_policy import prepare_decision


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
                 current_date: date | None = None):
        super().__init__()
        self._runtime = runtime
        self._today = current_date or date.today()
        self.state.conversation = conversation.model_copy(deep=True)
        self.state.message = message

    @start()
    def understand(self):
        state = self.state.conversation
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
            ))
        self.state.metrics.append(metric)
        self.state.decision, self.state.resumed, self.state.routing = prepare_decision(
            state, decision, self.state.message, self._today)
        self.state.routing["invalidated_reports"] = apply_context(state, self.state.decision.context)

    @router(understand)
    def route_turn(self):
        conversation = self.state.conversation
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

    @listen("direct_reply")
    def respond_directly(self):
        decision = self.state.decision
        # If a required field is missing, do not present speculative conclusions.
        lines = [decision.reply] if decision.reply and not self.state.questions else []
        question = next(iter(self.state.questions), decision.follow_up_question)
        if question:
            lines.append(question)
        self.state.reply = "\n\n".join(lines) or "How can I help with your trip?"

    @listen("specialist_research")
    def research(self):
        state = self.state.conversation
        sections = []
        used_ids = set()
        questions = list(self.state.questions)
        for action in self.state.actions:
            previous = supporting_findings(state, action)
            try:
                report, session, metric = self._runtime.research(action, SpecialistInput(
                    context=state.context, message=self.state.message,
                    pending_request=next((p.request for p in self.state.resumed if p.action == action), None),
                    previous_findings=previous,
                    candidate_limit=self.state.decision.candidate_limit,
                ))
                self.state.metrics.append(metric)
                state.evidence.extend(session.evidence.values())
                if action == Capability.DISCOVERY:
                    report = validate_discovery(report, state.context, session,
                                                self.state.decision.candidate_limit)
                    state.discoveries = report.candidates
                    sections.append(render_discovery(report, state.context))
                    for c in report.candidates:
                        used_ids.update(c.evidence_ids)
                else:
                    prior_ids = {key for f in previous for key in f.evidence_ids}
                    report = validate_report(report, session, prior_ids, ctx=state.context)
                    state.reports[action.value] = report
                    sections.append(render_report(action, report))
                    for finding in report_findings(report):
                        used_ids.update(finding.evidence_ids)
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
        self.state.reply = "\n\n".join(sections)
        prune_evidence(state)


class TripConversation:
    """One in-memory session. No global state, persistence or user database."""
    def __init__(self, runtime, current_date: date | None = None):
        self.runtime = runtime
        self.current_date = current_date
        self.state = ConversationState()

    def reset(self):
        self.state = ConversationState()

    def ask(self, message: str) -> TurnResult:
        if not message.strip():
            raise ValueError("Message must not be empty")
        started = perf_counter()
        flow = ConversationFlow(self.runtime, self.state, message.strip(), self.current_date)
        flow.kickoff()
        if not flow.state.reply:
            raise RuntimeError("Conversation flow did not produce a response")
        self.state = flow.state.conversation
        self.state.history.extend([Message(role="user", text=message),
                                   Message(role="assistant", text=flow.state.reply)])
        self.state.history = self.state.history[-12:]
        return TurnResult(reply=flow.state.reply, actions=flow.state.actions,
                          routing=flow.state.routing, metrics=flow.state.metrics + [{
                              "stage": "turn", "elapsed_seconds": round(perf_counter() - started, 3),
                          }])
