# System architecture

## Scope and status

This document describes the uploaded MVP RC2 source, not a proposed cloud architecture. The application runs locally using a CLI or FastAPI loopback UI. Hosted Vercel deployment, durable session storage, authentication and distributed budgets are future work.

## High-level architecture

![System architecture](diagrams/system-architecture.svg)

Editable diagram source: [Graphviz DOT](diagrams/system-architecture.dot). GitHub-renderable Mermaid representation:

```mermaid
flowchart TB
    U[Traveller] --> UI[Browser UI or CLI]
    UI --> C[TripConversation]
    C <--> S[(In-memory ConversationState)]
    C --> F[ConversationFlow per message]
    F --> R[Concierge via ConversationRuntime]
    R --> P[Context validation and routing policy]
    P -->|Direct reply or clarification| D[Direct renderer]
    P -->|Validated live lookup| L[DirectLookupSession]
    P -->|Specialist request| T[Capability task registry]
    T --> A[Travel / Planning / Visa agent + task]
    A --> W[Task-scoped research tools]
    W --> X[Provider adapters]
    X --> V[Tavily / configured Maps / FlightAPI]
    L --> X
    A --> Y[Typed report validation and compatible retention]
    Y --> S
    Y --> K[Compact grounded draft]
    K --> M[Optional bounded synthesis and validation]
    K --> I[Restricted live display when required]
    D --> O[User-facing response and permitted sources]
    M --> O
    I --> O
    L --> O
    O --> UI
    E[Offline evaluation runner] -.-> C
```

The arrows describe logical dependencies. The Flow coordinates sequencing and writes validated state; neither a specialist nor the LLM directly controls session authority. Direct lookups are dispatched by `TripConversation` after the Flow accepts their inputs.

## Layers

| Layer | Code | Responsibilities |
|---|---|---|
| Experience | `ui/api.py`, `ui/static/`, `scripts/chat_trip_planner.py` | Input, responses, safe diagnostics, trip reset |
| Session and flow | `flows/conversation.py` | In-memory state, per-turn kickoff, routing, aggregation |
| Agent execution | `services/conversation_runtime.py`, `agents/`, `tasks/` | Structured proposals, fresh sequential Crews and provider selection |
| Domain and policy | `models/`, `services/conversation*.py`, `structured_output.py` | Constraints, grounding, validation, invalidation, display |
| Research | `services/research.py`, `research_contract.py`, `tools/` | Scoped evidence, required research, quotas, bounded missing-tool recovery |
| Provider services | `services/web_*.py`, `maps_*.py`, `flight_search.py`, `visa_research.py` | Typed input/output, HTTP calls, normalization and safe errors |
| Quality | `evaluation/`, `scripts/run_evaluation.py`, `tests/` | Deterministic evaluation, judge review, diagnostics, regression gates |

## Runtime sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as UI / CLI
    participant S as TripConversation
    participant F as ConversationFlow
    participant C as Concierge runtime
    participant P as Policy / state
    participant A as Specialist runtime
    participant T as Research tools
    participant B as Response synthesis
    User->>UI: Latest travel message
    UI->>S: ask(message)
    S->>F: Fresh Flow with current state
    alt Recognized greeting
        F->>F: Local reply, no LLM
    else Other request
        F->>C: Context + bounded history + latest message
        C-->>F: Combined proposal
        F->>P: Validate context delta and prerequisites
        P-->>F: Accepted route or clarification
        alt Direct response / blocked
            F->>F: Render answer or necessary question
        else Validated direct lookup
            F-->>S: Accepted lookup, no provider payload in Flow
            S->>T: Execute once within shared limits
            T-->>S: Provider display and safe metadata
        else Specialist work
            loop Selected capabilities only
                F->>A: Typed task input
                A->>T: Bounded required/optional research
                T-->>A: Bounded result and evidence identifiers
                A-->>F: Typed report and metrics
                F->>P: Validate, retain only permitted results
            end
            alt Complete eligible web-generated draft
                F->>B: One optional tool-free presentation call
                B-->>F: Validated answer or fallback
            else Live, incomplete or disallowed
                F->>F: Render permitted result directly
            end
        end
    end
    F-->>S: Turn result or lookup ready
    S-->>UI: Reply, sources, status and metrics
    UI-->>User: Conversational answer
```

## Design boundaries

### Control plane vs execution

Intent and semantic extraction are model responsibilities. Authorization, validation, prerequisites, tool budgets and retained-state transitions are application responsibilities. The Concierge has no specialist research tools. Its proposal can be rejected or corrected. This avoids relying on a prompt alone to enforce safety or cost.

Each specialist has a typed task definition. The Flow only needs a capability registry; it does not construct a complex static multi-agent crew for all tasks. Selected capabilities are executed sequentially in the current implementation. There is no asynchronous parallel specialist execution.

### Model configuration

`llm.py` adapts OpenAI and Gemini through CrewAI. Pydantic settings and override objects let the router and specialist models differ. The historical hybrid setup uses GPT-4.1 for the Concierge and Gemini 3.6 Flash for specialists/synthesis. The judge uses a separate structured provider adapter. Settings for Groq/OpenRouter exist but those integrations are not enabled by `create_llm`.

### State and dependency management

The caller owns `ConversationState`; a fresh CrewAI Flow handles each message. Compatible reports are reused, invalidated when facts change, and pruned when no longer referenced. Crew memory, cache, automatic planning and tracing are disabled in the conversational runtime's one-task Crew builder. No vector database or durable repository stores conversations.

### Response boundary

Typed reports preserve research structure; user-facing text is a projection. One optional synthesis call improves presentation without adding tools. It is bounded, validated and falls back to the original compact rendering. Restricted live content is displayed separately with attribution and is not sent to the additional synthesizer or retained as a research report.

### Scaling boundary

The local UI holds a single chat and lock, and lookup counters are process-scoped. It is **not** a multi-tenant backend. An authenticated hosted design needs session isolation, concurrency control across instances, durable usage controls, policy review, and a tested deployment entrypoint; see [roadmap](ROADMAP.md). Cloud topology is not documented as existing functionality.

## Ownership and extension

New capability: define a typed report and task class, associate an agent identity, register the capability, add router/output constraints, update route prerequisite and state invalidation policy, implement report validation/presentation and add evaluation cases. Add external providers behind service adapters and narrow tool schemas. Do not make every new capability a separate model call on every turn.
