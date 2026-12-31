# Roadmap and release readiness

## Current state

MVP RC2 source includes the conversational UI/CLI, agent registry and tools, validation, in-memory session, optional bounded presentation synthesis and evaluation. The local single-user application is the current execution boundary. It is not yet deployed to Vercel, authenticated for multiple users, or backed by durable sessions.

The historical RC2 run passed all 212 deterministic checks but failed the strict comparative gate. Review the corrected-destination hotel reply, retained hotel comparison verbosity and any source-dependent critical claims before classifying the release as accepted. Safe fallback does not remove the need for manual factual review.

## Priority 0 — Private beta deployment (next)

- Freeze tested model/dependency versions, commit and tag a release candidate.
- Adapt the application to its selected host without stripping the local-only access protection or sharing one global chat between users.
- Decide on session isolation and expiration, concurrency control, secret management and access policy. The agreed Vercel design may need temporary external session storage; obtain explicit approval for stored data and provider terms first.
- Confirm dependency bundle/runtime constraints and request latency under the host's limits.
- Configure server-only credentials, access restrictions and spend/rate controls.
- Initially disable live Maps and FlightAPI and opt out of production conversation recording by default.
- Perform end-to-end deployment smoke tests: new user/session, greeting, constrained discovery, retained follow-up, destination correction, itinerary revision, reset, provider failure, unauthorized access and privacy boundaries.
- After actual successful deployment, add **DEPLOYMENT.md** with exact steps, configuration names, rollback and operating instructions. That document is deliberately not included now.

## Priority 1 — Quality and real product feedback

| Area | Improvement |
|---|---|
| Factual verification | Human-reviewed evidence and dates for high-impact visa, flight and road claims |
| Source coverage | Expand official visa domains, diverse destinations, local restrictions and fresh operator information |
| Context | Measure missed/incorrect updates and stale findings on varied genuine conversations |
| Narrow follow-ups | Improve directness and specificity of recommendations and comparisons |
| User experience | Collect user consented feedback on actual decisions, response clarity and uncertainty |
| Regression | Expand tests based on real failures; retain held-out cases and manual verification |

## Priority 2 — Production resilience and measured performance

- Session-level and global spending ceilings; per-provider usage accountability.
- Distinguish provider outage, denied/invalid request, no result and degraded service in monitoring.
- Observe p50/p95 turn latency, stage timing, token usage and cost per successful user session, including failed work.
- Compare optimization candidates using matched configurations, repeated measurements and accuracy gates; do not promote on token/latency improvement alone.
- Explore parallelism only for independent, useful tasks and only after isolation and dependency design are clear.
- Consider durable stores or permitted TTL-aware caching only once data-use, provenance, freshness and invalidation policy are defined. Travel prices and entry/road rules should not be treated as evergreen facts.

## Priority 3 — Product expansion (hypotheses)

- Better user-defined trip preferences, accessibility and varied family compositions.
- Date-specific hotel inventory, bookings, activities and payment only after suitable provider contracts.
- Use route matrices with a genuine scheduling/optimization module respecting opening hours, dwell times and transport constraints; pairwise distance alone is insufficient.
- Optional personal trip history and multi-device continuity with explicit authorization and deletion.
- Multilingual and broader domestic/international coverage.

## Out of scope for this release

No new architectures, generalized persistence, vector search, fine-tuning, booking or autonomous purchasing, durable research cache, fully automatic route optimization, or guaranteed factual/legal advice. Add functionality only when product feedback or a demonstrated reliability gap justifies the complexity.

## Acceptance checklist

- [ ] Full local tests pass in the intended Python 3.13 environment.
- [ ] Latest release assumptions and unresolved critical evaluations manually reviewed.
- [ ] Private access and session ownership verified on every hosted request.
- [ ] No secrets, raw restricted data or private transcripts in Git or hosted logs.
- [ ] Hosted provider configuration, timeouts, spend controls and error handling tested.
- [ ] Multi-turn smoke test succeeds without stale context or cross-session data.
- [ ] Actual deployment and rollback steps documented after verification.

Items remain unchecked because the supplied repository and diagnostics do not establish successful hosted operation. Update the checklist with observed evidence, not assumptions.
