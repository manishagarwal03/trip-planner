# Technical decisions and trade-offs

This is a decision history derived from the implemented code and the project's supplied experiments. It is not a specification of a new architecture. Earlier implementations remain in the repository for learning, benchmarking and compatibility. The current MVP uses the conversational Flow.

| Decision | Rationale | Cost/limitation |
|---|---|---|
| CrewAI + typed Python domain models | Learn an agent framework while retaining application-level contracts and validation | Provider/framework version behaviour must be tested; dependency weight |
| One capability per task definition, reusable identities | Separate role, instructions, tools and output contracts | Still need lifecycle/policy changes for new capabilities |
| Conversational demand-driven execution | Avoid asking every specialist to research every option on every turn | Intent quality and retained context become central reliability risks |
| Combined Concierge proposal | Usually one call for intent and grounded context extraction | Complex proposals need validation, careful repair and provider compatibility |
| Explicit state + no Crew memory/cache/planning | Predictable context, field ownership, invalidation and metrics | No durable cross-session reuse; more application policy |
| Read-only provider tools | Research facts with structured inputs, evidence and budgets | Variable availability, external costs and provider terms |
| Support direct lookups and specialist work | Simple determinate lookups should not require a full research crew | Direct outputs use dedicated permitted rendering, separate from advisory synthesis |
| Validate after generation | Prompt alone does not reliably enforce all exclusions/constraints | May produce fewer provisional candidates; communicate uncertainty |
| Bounded missing-tool recovery | Fix omitted mandatory research without runaway retries | Safe incomplete response when provider fails or no usable data |
| Optional presentation synthesis | Separation of fact collection and user-friendly explanation | Additional LLM cost, possible validation fallback |
| Accuracy-first regression gate | Protect quality before latency/token optimization | Stochastic tests and unverified claims require manual review |
| No durable product persistence before beta | Keep learning and MVP scope focused | A hosted service needs isolated state and access controls before deployment |

## Evolution and lessons

### 1. Personas and task formulation

The first experiments compared generic and specialist personas, different levels of role detail and candidate list sizes. Results showed that an instruction to exclude a country did not guarantee the LLM would obey. The user-observed example included Oman despite explicit exclusions. Longer personas were not a substitute for eligibility checks.

**Decision:** use typed candidate lists and deterministic filtering/qualification as a second boundary. Do not pad the list with known invalid candidates just to reach a requested count. A returned candidate can still need subsequent feasibility verification.

### 2. Stage-based travel research

Early workflow split candidate discovery, primary transport and local transport into tasks, then explored per-candidate validation and tools. One historical sequential tool-backed run took about 410 seconds and reported 365,554 cumulative tokens over nine stages (five primary candidates and three local shortlist entries plus discovery). That highlighted the expense of researching all destinations before the traveller had chosen one. It is not directly comparable to later 21-turn evaluation runs.

**Decision:** make discovery, transport, hotel, visa and itinerary demand-driven; research the current question, retain validated findings for compatible follow-ups, and avoid speculative work.

### 3. Tool adapters and usage controls

Search and extract were introduced for current evidence; Maps routes, Places, route matrices and FlightAPI were integrated and tested independently. Provider problems included missing explicit flight segment modes and conflicting reference IDs in return-flight responses; parser normalization and quarantining improved resilience. CrewAI/Pydantic deep-copy behaviour also required task-scoped shared ledgers to preserve quotas.

**Decision:** services validate request/response contracts independent of model wrappers, use strict capability exposure, keep a single reservation ledger across direct and specialist access, and treat empty or malformed outcomes as limitations.

### 4. State and structured output

Multi-turn corrections, origin/destination distinctions, nationality vs residence, incomplete family details and context grounding exposed regressions. Structured model output could fail due to schema complexity. Repeated prompts and heuristic checks alone did not solve it.

**Decision:** compact proposal contracts and grounded context updates, bounded structured-output repairs, explicit invalidation, prerequisite gating and pending requests. Keep semantic interpretation with the model, not a giant collection of deterministic intent classifiers. Use targeted deterministic checks to protect facts and authorization.

### 5. Conversational presentation

The research output was often verbose and exposed technical evidence identifiers. The latest-question focus and usefulness of follow-ups mattered more than reproducing all data.

**Decision:** keep structured research in memory, render compact sections and invoke an optional tool-free synthesis only on eligible generated web content. Preserve protected qualifications and reject unsupported structural changes. Direct/live rendering stays separate. RC2 increased synthesis output allowance (3,072 → 6,144, smaller caller limits respected) because two failed RC1 outputs were near the old cap, mostly reasoning. This suggested budget pressure, but original raw outputs were not retained so truncation was not proven.

### 6. Accuracy-first experimental discipline

After evaluation tooling was added, two optimization experiments were rejected:

- Faster model path for synthesis: a matched eight-turn comparison measured a 77.79% synthesis-time reduction, but quality/health regressions and incomplete baseline coverage failed the gate.
- Compact Concierge prompt: a 13-turn comparison reduced Concierge prompt tokens by 5.65%, yet overall reported production tokens/time increased and additional health issues appeared; the gate failed.

**Decision:** restore the 4C.6 production model configuration, retain comparison diagnostics, and restrict further pre-release work to bounded correctness fixes. RC2 remains a release candidate with residual judge/verification limitations; the system is not certified as factually accurate. Source: historical user-supplied evaluation comparisons, see [Evaluation](EVALUATION.md).

## Open architecture decisions for hosted beta

- Choose isolated session mechanism with agreed data retention and security guarantees.
- Determine how authentication is enforced on every hosted endpoint and how usage is rate-limited across instances.
- Validate Python runtime compatibility, dependency size, function duration and filesystem assumptions.
- Preserve model configuration while measuring hosted latency and cost.
- Keep live Maps/FlightAPI off initially; check usage, storage, attribution and consent with actual provider agreements.

These decisions are not implemented by the uploaded source. Do not let a deployment adapter silently weaken local permissions or validation.
