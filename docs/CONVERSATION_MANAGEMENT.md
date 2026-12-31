# Conversation state and response management

## State is explicit and owned by the application

`TripConversation` retains a Pydantic ConversationState in memory and creates a fresh ConversationFlow per message. The local API instantiates one chat per server process. The context model holds facts, not unbounded language-model memory.

| State component | Examples |
|---|---|
| TripContext | Origin/destination and country, dates/duration, travellers/party size, travel scope, drive limit, budget, excluded countries, preferences, passport nationalities, residence, accommodation/mobility, itinerary preferences |
| History | Recent user and assistant messages; bounded to latest 12 messages after successful turns |
| Discoveries | Provisional candidate shortlist |
| Reports | Typed hotel, transportation, visa and itinerary reports |
| Evidence | Referenced provenance metadata; pruned when not needed |
| Pending actions | Requested capability, required field, clarification and original request |

A normal Concierge prompt contains latest message, structured context, bounded last four messages (assistant text up to 250 characters, user text up to 500), candidate summaries, available reports, pending actions, available live capabilities and reference date. It is not a full conversation transcript or a copy of internal raw sources.

## Context lifecycle

```mermaid
flowchart TD
    A[User turn + confirmed context] --> B[Combined intent and grounded update proposal]
    B --> C{Validate values and exact grounding}
    C -->|Unresolved material change| D[Retain safe context / ask specific clarification]
    C -->|Accepted update| E[Apply validated context]
    E --> F[Invalidate dependent reports and prune evidence]
    F --> G{Action prerequisites met?}
    G -->|No| H[Pending action with original request]
    H --> I[Ask necessary question]
    I -.-> A
    G -->|Yes| J{Compatible retained result?}
    J -->|Yes| K[Recommendation / comparison / recap]
    J -->|No| L[Only requested specialist research]
    K --> M[Render validated answer]
    L --> M
    M --> N[Update permitted state and bounded history]
    N -.-> A
```

The language model may suggest field updates but the service validates explicit grounded quotes, allowed values and domain consistency. The system distinguishes material changes from soft optional preferences. Unresolved material changes can block dependent research; independently valid fields may be retained according to policy. Advisory transport can use the latest question without overwriting the confirmed trip; degraded turns restrict live lookups. These safeguards avoid treating all incomplete inputs alike.

## Invalidation rules (representative, not exhaustive)

| Change | Effect |
|---|---|
| Different destination/country | Invalidate affected reports; avoid stale destination research |
| Country refined to base city | Re-evaluate transport/hotel/itinerary; compatible explicit route can survive |
| Dates changed after confirmation | Invalidate transport, hotel, visa, itinerary; clear discovery |
| Dates supplied for the first time | Keep compatible prior research as reference, clear old primary options/hotel prices and recheck availability |
| Origin, party, scope or duration | Invalidate relevant reports and shortlist |
| Passport nationality/residence/permit status | Invalidate visa and itinerary |
| Budget, exclusion, flight limits | Invalidate dependent research; clear discovery where required |
| Dietary/accommodation/mobility preferences | Re-evaluate relevant reports |
| Requested places or itinerary pace | Invalidate itinerary; use compatible prior plan for revisions |

See `services/conversation.py:apply_context` for exact behaviour. Pending actions resume only when policy and intent permit. Reset clears trip state, **not** the process's paid tool budget.

## Retained research

A request such as “which of these is best?” can be answered from a compatible retained shortlist. Policy verifies candidate identity and exclusions and avoids replacing the shortlist with the comparison. Similarly a scoped hotel recap can reuse retained data. If trip facts changed, research is incompatible or no suitable candidate exists, the application asks for clarification or researches the current request rather than using stale facts. No shared cross-user cache is implemented.

The typed transport report may merge compatible independent sections; most other newly validated reports replace their prior versions. Tool evidence metadata is pruned to identifiers still referenced by the report or shortlist.

## Presentation as a separate concern

Validated research is rendered into a compact draft, with sources separated from normal advice. Optional synthesis improves readability and follow-up relevance; it is a single tool-free LLM call, using the specialist provider. It receives bounded generated text, selected context and recent user messages; not raw provider pages, source payloads or report history.

Guardrails reject malformed output, unexpected options, new numeric claims, missing/reordered labels or missing protected wording. These are structural/content safeguards, not a factual verification engine. The RC2 implementation permits up to 6,144 output tokens (including reasoning; smaller configured limits respected), a 30-second timeout cap and no synthesis retry. Input/output character limits are 24,000/14,000. When validation fails, the original compact draft stays authoritative for display. A narrowly scoped retained-hotel public-transport comparison has a local fallback that preserves available location/rationale/access information and restrictions without inventing a verified ranking.

Required clarifications come from Flow policy. An optional model follow-up is kept only if useful and not redundant. Live/uncertain or incomplete research is not forwarded to the extra presentation call; restricted live display follows a separate path. Result text is not proof of current travel feasibility.

## Operational notes

The local UI exposes `GET /`, `GET /api/state`, `POST /api/chat`, `POST /api/reset` and static CSS/JS. A process token, loopback-only host/origin checks, no-store headers and a lock protect local interaction. It returns a selected context snapshot rather than full internal state; a second overlapping request can receive 409. This is **not authentication or multi-user isolation**.

Optional local session recording is opt-in and implements provenance-based reply omission. Evaluation artifacts are diagnostic-only. Do not enable recording for real users by default. The deployment work must define session ownership, data lifetimes, distributed concurrency and provider policy before any external storage or public access.
