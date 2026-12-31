# Business use case — Conversational travel planning

## Executive summary

Trip Planner addresses the fragmented experience of planning a trip before booking. Travellers frequently have a rough intent, a limited budget and multiple constraints but do not yet know the destination or the order in which decisions should be made. The product acts as an interactive travel adviser: it remembers confirmed trip details, discovers viable alternatives, researches relevant questions and progressively turns decisions into a practical itinerary.

The MVP demonstrates the workflow; it does not establish product-market fit, revenue, savings or factual accuracy across all destinations.

## Problem

Planning a family trip may require separate searches for possible destinations, nonstop flight routes, driving times, hotels, dietary options, visa eligibility and activities. Information is dispersed, changes over time, and is often presented without the traveller's particular needs in mind. Generic AI answers may also overlook exclusions, invent availability, or reuse an outdated assumption after a change.

The problem is not simply finding travel information. It is helping a traveller decide what to do next while maintaining context and distinguishing facts from assumptions.

## Target users and jobs to be done

| Segment | Typical need | Product value hypothesis |
|---|---|---|
| Families | Comfortable, child-friendly journeys within a budget | Fewer irrelevant options and better visibility of trade-offs |
| Short-break travellers | Destination selection with tight time constraints | Compare feasibility before committing to a destination |
| Road-trip travellers | Driving times, stops, local mobility and restrictions | Practical planning beyond air travel |
| Independent international travellers | Accommodation, dietary needs and visa research | Consolidated advice with clear unresolved requirements |

Initial focus: leisure users planning a short family holiday, who make incremental decisions and care about convenience. Broader applicability is a hypothesis, not measured demand.

## Representative journey

Consider a family of three based in Dubai planning five days, with a budget of AED 12,000, direct flights under four hours, excluded countries, vegetarian food and nature/mountain interests.

| User step | System behaviour | Decision outcome |
|---|---|---|
| Share rough trip intent | Capture origin, duration and known preferences | Recognize missing choices without forcing a long form |
| Ask for destinations | Discover and validate provisional candidates | Compare plausible options and uncertainty |
| Ask which is best | Use the retained shortlist when compatible | Preference-based recommendation, not guaranteed eligibility |
| Select a destination | Update trip context; invalidate conflicting research | Focus subsequent work on the chosen trip |
| Ask about hotels and transport | Invoke only the relevant specialists; narrow research | Shortlist lodging and assess local mobility |
| Ask about visa | Request or use grounded identity information and official sources | Preliminary guidance and conditions to verify |
| Ask for itinerary | Combine compatible findings and requested places | Draft plan with travel/availability caveats |
| Change dates or destination | Revalidate context and affected reports | Avoid presenting previous research as current |

The scenario illustrates product intent. Any real destination, price, duration or legal claim remains provisional until researched and verified.

## Product design principles

1. **Conversation before workflow.** A user can ask for hotels alone, ask a simple question, or progress through an entire trip. No forced end-to-end pipeline.
2. **Decision support over exhaustive reports.** Lead with a direct answer, meaningful options or a practical recommendation. Keep sources accessible separately.
3. **Respect hard constraints.** Deterministic checks protect excluded countries, journey feasibility and grounded context. Unknowns are not confirmations.
4. **Trust through transparency.** Identify material limitations and indicate when a lookup is missing, unavailable or incomplete.
5. **Cost is a product constraint.** Pay for relevant research rather than invoking every specialist. Reuse compatible results and bound tool calls.

## MVP value proposition

A single conversation that takes a traveller from an open-ended holiday idea to a research-informed plan, while preserving preferences and exposing trade-offs.

Potential differentiation compared with a generic assistant: typed trip context, specialized tasks, tool budgets, evidence identifiers, targeted reuse and evaluation. These are implemented design characteristics, not proof that the product outperforms competitors.

## Business model hypotheses

- **Consumer freemium:** limited advisory planning, paid higher usage or richer research.
- **Premium trip planning:** more extensive options, date-specific research and tailored itinerary revisions.
- **B2B/API:** reusable planning capabilities for travel businesses and concierge services, subject to commercial integrations and provider terms.

Do not assume commissions, affiliate agreements, prices or revenue. Booking integrations are explicitly out of scope.

## Success measurement

| Objective | Proposed measure |
|---|---|
| Make useful progress | Percentage of sessions with a selected destination or usable itinerary |
| Respect user intent | Constraint violations, stale context, missed latest question |
| Earn trust | Verified material claims, user corrections, unresolved conditions |
| Make answers easy to act on | User-rated relevance, concision, usefulness of follow-ups |
| Sustainable execution | Cost per successful task/session, p50/p95 latency, external calls |
| Product retention | Return rate, trip revisions completed, feedback on recommendations |

A private beta should establish the baseline for these metrics. Define consent and retention policy before collecting user conversations. Review failed and unverified critical claims rather than equating automation with truth.

## MVP and non-goals

Delivered: conversational discovery, transport, hotels, supported visa research, itinerary creation/revision, optional paid-provider lookup, quality evaluation and a local UI.

Not delivered: booking, payment, guaranteed hotel inventory, guaranteed fare availability, comprehensive global visa rules, automatic optimal route scheduling, persistent user accounts or public production hosting.

## Go-to-market and next steps

Start with a private beta of a small set of consenting users. Test real, diverse trip types with different origins and constraints. Ask whether the assistant helped them reach a decision, not just whether the response sounded good. Prioritize evidence reliability, session isolation and secure access before broadening distribution. Treat repeated user problems, verified data coverage and measured cost as inputs to future investment.

The enduring product opportunity is to support decisions in context. Adding more tools or agents is useful only when it improves that outcome.
