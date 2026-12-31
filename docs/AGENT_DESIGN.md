# Agent and task design

## Why this is a conversational multi-agent system

The system separates reasoning roles from tasks. A capability is not synonymous with an agent: the same Travel agent identity handles destination and transport work; the Planning identity handles both hotels and itineraries. The Concierge coordinates the latest request, not a fixed pipeline of research stages.

```mermaid
flowchart LR
    U[Latest user turn] --> C[Personal Travel Concierge]
    C --> P{Application validates proposal}
    P -->|No research needed| D[Reply / clarify]
    P -->|Simple lookup| L[Direct lookup]
    P -->|Discovery| T[Travel Agent]
    P -->|Transport| T
    P -->|Hotel| H[Planning Agent]
    P -->|Itinerary| H
    P -->|Visa| V[Visa Agent]
    T --> O[Typed outputs]
    H --> O
    V --> O
    O --> Q[Validate and present]
```

## Actual registry

| Intent/capability | Task class | Identity | Output type |
|---|---|---|---|
| Understand turn | `UnderstandTurnTask` | `ConversationRouterAgent` | `ConversationProposal` |
| Context-only extraction (compatibility/split runtime) | `ExtractContextTask` | `ContextExtractionAgent` | `ContextExtractionProposal` |
| discovery | `DestinationDiscoveryTask` | `TravelAgent` | `DiscoveryReport` |
| transport | `TransportationTask` | `TravelAgent` | `TransportationReport` |
| hotel | `HotelResearchTask` | `PlanningAgent` | `HotelResearchReport` |
| visa | `VisaResearchTask` | `VisaAgent` | `VisaResearchReport` |
| itinerary | `ItineraryTask` | `PlanningAgent` | `ItineraryReport` |

Sources: `trip_planner/tasks/conversation.py`, `trip_planner/tasks/chat/`, `trip_planner/agents/`.

There is no standalone hotel agent class in the current mapping. Context extraction is normally inline in the combined Concierge proposal, rather than an unconditional second agent call.

## Design of an execution unit

- `BaseAgent` builds a fresh CrewAI Agent from the identity and LLM overrides.
- `BaseTask` associates task instructions, an agent class and a typed output model.
- `ResearchTask` extends this with a ResearchSession, tool budgets, bounded payloads and conservative evidence requirements.
- The Capability registry maps five specialist capabilities to definitions.
- `ConversationRuntime._execute` constructs one Crew containing one agent and one task, sequential process, no automatic planning/memory/cache/tracing; the Flow orchestrates among tasks.

Fresh Crew instances simplify per-task metrics and avoid carrying unintentional framework context. State is passed explicitly as a typed task input. The legacy batch travel research crew and earlier agent/task factories are retained for experiments and compatibility, not the normal chat execution route.

## Concierge decision

The primary router combines intent, grounded context changes, action proposals, pending resumption and direct lookup parameters in one structured proposal. The runtime validates and normalizes it; the Flow checks context before applying it. The design prefers one model call for the normal path but permits bounded repair on structured contract failure and context audit when required. A narrow greeting guard can respond without an LLM.

Allowed high-level outcomes are a direct answer/clarification, a direct tool lookup, or specialist work. Retained views support recommendation, comparison and recap where compatible. Intent guards are for specific safety and coherence checks; semantic interpretation remains model-based.

## Specialist work

**Travel:** discovery finds provisional options (not a guarantee that all constraints are verified). Transport covers primary journey and local mobility, including road restrictions when requested. These are combined in the conversational capability rather than mandatory separate primary/local stages.

**Planning:** hotel research considers location, traveller profile and requested amenities; itinerary planning uses available findings and named places. Both share an identity but have distinct instructions and output contracts.

**Visa:** researches entry conditions tied to known destination, nationality and residence. It uses reviewed official authority hints and extraction; unsupported authority coverage or missing identity is reported as an unresolved requirement, not guessed.

## Context and recovery

Research tasks receive the current validated context, latest or resumed request, compatible supporting findings and bounded prior candidate references. They do not generally receive a raw transcript or all other tasks' outputs. A specialist is not authorized to mutate the trip context.

If the selected capability requires a tool that the model omitted, the research contract may allow one bounded recovery Crew using the existing session and only the missing tool(s). A failed, denied, unavailable, empty or already used restricted live lookup is not replayed by this mechanism. A precise explicitly required live flight query can be prefetched by Python if all parameters are grounded, avoiding a model's failure to call the required tool. Otherwise appropriate limitations are displayed. This is not a general deterministic replacement for the LLM.

## Development pattern

To add a future capability, extend capability and report contracts; implement a scoped task definition and choose the appropriate identity; add registry entry, prompt proposal fields if needed, validation and policy requirements; update presentation and tests. Keep the same construction abstractions rather than inventing another orchestration framework. A new tool is not automatically a new agent.
