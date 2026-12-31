# Research and external tool integration

## Overview

The LLM proposes or invokes relevant research; deterministic services validate parameters, normalize provider data, enforce quotas and preserve evidence metadata. Providers remain interchangeable at the service boundary where practical. The current implementation is provider-specific where its contract, schema, licensing or attribution differs.

## Capability matrix

| Service / provider | Function | Access in current conversation |
|---|---|---|
| Tavily Search | Find web sources and bounded snippets | Specialist research; required for discovery, visa and explicit road restrictions |
| Tavily Extract | Retrieve relevant sections of previously discovered URLs | Bounded specialist research; required official entry extract for visa |
| Google Maps Experience Places | Generated place summaries with source/attribution links | Optional direct lookup or eligible hotel/itinerary specialist with live policy |
| Google Maps Experience Route | Agent-compatible route distance and duration with attribution | Optional eligible specialist, using public endpoints |
| Google Routes compute route | Deterministic route result, distance, duration, match/warnings | Direct lookup and standalone tool experiment; distinct from Experience route |
| Google Routes route matrix | Pairwise travel times and distances | Direct lookup/experiment, not an automatically invoked itinerary optimizer |
| FlightAPI | One-way/return fare snapshots and constrained itinerary filtering | Direct lookup or eligible specialist; paid policy and grounded inputs |
| Visa source research | Reviewed official domains; search and extraction | Visa specialist; standalone source-retrieval experiment |

See `trip_planner/services/{web_search,web_extract,maps_places,maps_experience_route,maps_route,maps_route_matrix,flight_search,visa_research}.py`. Crew wrappers are in `trip_planner/tools/`. A provider adapter's existence does not mean it is exposed to every agent or chat turn.

## Execution and evidence

```mermaid
flowchart TD
    A[Selected specialist task] --> B[Required research contract + tool exposure]
    B --> C[Validate input and reserve budget]
    C -->|Denied / invalid| D[Safe limitation, event metrics]
    C -->|Allowed| E[Provider service call]
    E --> F[Normalize and validate response]
    F --> G[ResearchSession: evidence IDs and bounded model payload]
    G --> H[Typed specialist report]
    H --> I[Check contract and report evidence]
    I -->|Usable, eligible web result| J[Retain permitted report and render]
    I -->|Required call omitted, retryable| K[One recovery, existing budget only]
    K --> C
    I -->|Incomplete, failed or denied| D
    I -->|Restricted live result| L[Display with attribution; no retained live report]
```

For search, evidence is attached to usable returned content with a URL. Extract is limited to discovered URLs; visa extraction is further checked against reviewed destination authority domains. Evidence IDs map to provider, retrieval time, scope, URL/title and attribution metadata. Raw source text is used in bounded task payloads, not the conversation history. A task-local visa extract map supports validation. Evidence IDs and bounded inputs improve auditability but are not proof that a claim is true.

The tool wrapper and provider adapter are separate: the wrapper owns model-visible schema and tool execution boundary, while the service can be tested independently and called from CLI/direct paths. ResearchSession shares its quota and provenance ledger when CrewAI/Pydantic deep-copy tool instances; this avoids accidentally resetting counters or copying thread locks.

## Current ceilings

Per-specialist task, from `ResearchTask.budget()`:

| Task | Search | Extract | Legacy Maps route wrapper calls |
|---|---:|---:|---:|
| Discovery | 2 | 0 | 0 |
| Transport | 2 | 1 | 0 |
| Hotel | 2 | 0 | 0 |
| Visa | 2 | 1 | 0 |
| Itinerary | 1 | 0 | 0 |

Search results limited to three per call; search content capped at 1,000 characters per result, extraction at 3,000. These are ceilings, not call targets. Payload compaction further bounds what goes to the model.

Optional live tool ceilings, separate from the above:

| Capability | Places | Experience route | Flights |
|---|---:|---:|---:|
| Discovery | 0 | 1 | 1 |
| Transport | 0 | 2 | 1 |
| Hotel | 1 | 1 | 0 |
| Itinerary | 2 | 2 | 1 |
| Visa | 0 | 0 | 0 |

Actual exposure is the intersection of capability, policy, verified prerequisites and remaining shared lookup quota. DirectLookupSession shares Maps and flight counters with live specialist work. Matrix element budget defaults to 25 and an invocation counts toward the shared Maps budget. UI defaults to zero live calls; budgets are process/session scoped and survive chat reset, not restart or distributed deployment. They are not a durable provider spend cap.

## Provider-specific quality checks

### Flights

`flight_search.py` builds typed search parameters, joins itinerary/leg/segment/place/carrier references, detects conflicting identifiers and quarantines malformed records. It checks requested airports, dates, nonstop and elapsed journey limits, including both directions for round trips. Explicit mode may be missing; the adapter conservatively infers flight mode only from matching flight/carrier information and discloses the inference. Displayed fares are snapshots, not confirmed inventory, fare inclusions, currency/passenger totals or bookings.

### Maps

Routes return estimates with source limitations; drive routes do not establish rental permission, road safety/legal access or live traffic unless indicated. Matrix cells are directional, with null unavailable values distinct from zero distance. A matrix can help a future optimizer, but the current planner has no automatic route-order optimization implementation. Places summaries are preliminary, not verified hotel amenities, room availability or date-specific prices.

### Visa

The authority allowlist currently reviews Georgia, Armenia, Azerbaijan, Jordan, India and the United Arab Emirates. It is not a complete visa database. A qualifying official URL is not proof of current eligibility; nationality, residence and permit status matter. The application does not guarantee border admission. Expansion requires reviewing authoritative sources and tests, not just adding an LLM prompt.

## Policy and retention

- Use public place inputs only; validation includes narrow checks for prohibited personal data, not a complete PII detector.
- Direct lookups are validated and rendered outside the LLM/Flow payload path. Explicit slash commands are CLI/debug support; the browser rejects them.
- Agent-assisted live Maps/flight access requires an explicit no-training/no-improvement configuration confirmation, tracing disabled and, for flights, active paid subscription confirmation. These are application gates, not a legal certification of terms.
- Live outputs are transient and displayed with required source/attribution; they are not sent to the extra presentation model, written as retained reports, or archived as raw replies. Tool failures do not justify inventing unavailable results.
- The ordinary web-generated research route can retain validated reports/evidence metadata in memory; actual provider terms and retention policy still apply.
- API keys are server-side settings. Do not send them into prompts, tool arguments or logs.

## Development and testing

```bash
uv run python -m scripts.experiment_web_search --mode direct
uv run python -m scripts.experiment_web_research --mode direct \
  --url "https://example.com" --query "relevant travel information"
uv run python -m scripts.experiment_maps_route_matrix \
  --place "Rike Park, Tbilisi, Georgia" \
  --place "Liberty Square, Tbilisi, Georgia" --travel-mode WALK
```

These are provider call examples, not offline tests. They require credentials/permission and may incur charges. Consult each script's `--help` before use. The dedicated provider and tool tests mock calls; the evaluation's web-only regression disables paid Maps/FlightAPI calls while still using web and LLM providers.
