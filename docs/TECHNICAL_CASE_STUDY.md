# Engineering case study — Building an accuracy-first agentic travel adviser

## Objective

Explore practical agentic AI engineering through a real product-shaped problem: turn a traveller's conversational constraints into an actionable travel plan, while addressing the common LLM failure modes of invented facts, lost context, unnecessary tool use and excessive latency.

The project uses Python, CrewAI, typed Pydantic models, external research tools, explicit orchestration and an evaluation framework. It is a local MVP release candidate, not a commercial production deployment.

## The engineering challenge

A travel conversation is incremental and nonlinear. A user might ask for candidate destinations, choose one, change dates, compare only existing hotels, ask for visa requirements or independently request the quickest route. A single prompt containing all research requirements often calls tools unnecessarily; a fixed multi-agent pipeline is equally inefficient for a narrow question.

The architecture had to balance:

- Semantic flexibility against verified and immutable constraints.
- Domain specialization against model-call overhead.
- Fresh research against cost and retention restrictions.
- Concise advice against preservation of important uncertainty.
- Performance against measured regression quality.

## Solution

The initial batch research approach was replaced with conversational orchestration:

1. **Concierge** understands the latest request and proposes grounded context changes and an execution path.
2. **Application policy** validates those changes and selects accepted work, or asks for an unresolved required field.
3. **Capability registry** invokes only the relevant Travel, Planning or Visa task, with a typed output contract and scoped tools.
4. **Research services** normalize external provider responses, maintain evidence identifiers and enforce usage limits.
5. **State service** retains compatible validated reports, invalidates changed assumptions and prevents stale research from leaking into a new trip.
6. **Presentation layer** prepares a readable answer with optional validated synthesis, while keeping restricted live data separate.
7. **Evaluation runner** measures execution contracts and answer quality independently.

This is a hybrid architecture: language models perform intent and research reasoning, while deterministic code enforces non-negotiable contracts.

## Difficult decisions and outcomes

### Separate specialist tasks, not unnecessary agents

The same Travel identity supports discovery/transport; Planning supports accommodation/itinerary. Different tasks have their own scopes, budgets and result models. This avoids duplicating personas and invoking a large fixed crew.

### Use a combined router without surrendering control

The Concierge usually proposes intent and context updates in one call. Structured validation, grounding, pending action and context policies prevent the model from authorizing itself. Targeted repairs handle invalid proposals rather than repeatedly reconstructing state with new agents.

### Evaluate real behaviour, not only whether the LLM calls a tool

An agent can ignore a required tool despite receiving it in the schema. The application checks observed tool results and may perform bounded missing-tool recovery within the original budget. Precise explicit flight searches can be dispatched directly when prerequisites are grounded.

### Keep accuracy above headline latency

Some experiments improved a single performance metric but failed regression checks. Restoring the previous configuration was an intentional product and engineering decision. Response validation is fail-soft: an imperfect but grounded compact answer is preferable to a polished unsupported one.

## Evidence from the MVP

| Validation | Outcome |
|---|---|
| Versioned web-only regression | 21 turns, 212 deterministic assertions passed |
| Judge review (RC2) | Zero explicit fail verdicts; 12 unverified critical criteria |
| Presentation reliability | 11 of 14 synthesis attempts applied; three safe fallbacks |
| Observed production execution time | 497.792 seconds across 21 turns versus 564.477 seconds in 4C.6 |
| Reported production usage | 330,183 tokens |
| Regression acceptance | Strict comparator failed; targeted manual review remains necessary |

These historical figures are supplied by the project owner's evaluation runs. They are not independent factual accuracy measurements and do not establish performance improvement causality, user adoption or commercial outcomes. The regression suite uses synthetic prompts rather than real customer validation. See [Evaluation](EVALUATION.md).

## What I would do differently next

Start with a smaller conversational MVP and define evaluation scenarios sooner, before spending significant effort on deep per-candidate research. Separate source-verifiable quality from conversational quality from the outset. Implement short-lived isolated sessions, provider usage governance and operational security as part of the hosted deployment boundary, not a rewrite of the agent layer. Expand the dataset based on real survey and observed product failures before adding agents or caching.

## Portfolio summary

This project shows a complete design loop: problem definition, tool integration, orchestration, context management, defensive validation, user experience, benchmark design and evidence-based release decisions. The central learning is that agentic AI needs a product goal and explicit contract boundaries. More model calls and richer prompts are not necessarily better; the application must know when to ask, when to research, when to reuse, when to say it does not know, and when to stop.

The next milestone is a secure private hosted beta with independently reviewed critical claims and measured user feedback, rather than a claim of perfect accuracy.
