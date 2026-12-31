# Evaluation and quality strategy

## Why evaluation matters

Travel planning includes factual research, interpreted constraints, multi-turn state and user experience. A fluent answer can still be materially wrong; a safe fallback can be correct but less useful. We evaluate execution contracts and answer quality separately. Neither a single exact-match assertion nor a language-model judge establishes factual truth.

## Architecture

```mermaid
flowchart LR
    D[Versioned synthetic dataset] --> R[Evaluation runner]
    R --> A[Fresh TripConversation per case]
    A --> O[Turn result / state / tool events]
    O --> C[Deterministic assertions]
    O --> P{Judge eligible?}
    P -->|Web-only + permission + safe payload| J[One structured judge call]
    P -->|Live / uncertain or disabled| S[Skipped / unverified]
    C --> E[Diagnostic-only artifact]
    J --> E
    S --> E
    E --> B[Matched-baseline comparator]
    B --> M[Manual factual and UX review]
```

## Versioned dataset

`experiments/evaluation/travel_cases_v1.json` — schema version 1, dataset version 1.0.0, reference date 2026-12-29. SHA-256 of the uploaded source copy:

`d426e433c85cd4a7f9f283f26c2a36411664bda7e8904eba4dbcddeb4ac7d494`

| Suite | Cases | Turns | Purpose |
|---|---:|---:|---|
| smoke | 3 | 7 | Greetings/setup, domestic road, incomplete visa identity |
| regression | 4 | 21 | Family journey, hotel-only, solo itinerary, corrected destination |
| challenge | 4 | 8 | Unknown family composition, conflicting dates, impossible constraints, ambiguous destination |
| live | 3 | 4 | Live Maps routes, places and flight lookup |
| Total | 14 | 40 | Synthetic multi-turn dataset |

The runner separates web-only and live profiles. Select a compatible profile; paid lookups require explicit opt-in. Normal evaluations use real web and LLM calls unless dry-run is selected. Fixed reference dates and execution dates are recorded; comparison requires matched conditions and full baseline scope.

## Three levels

1. **Offline deterministic tests**: domain models, context extraction, policy, candidate filters, tool request/normalization, evidence budgets, UI, synthesis contracts, evaluation and regression logic. Use fixture responses and mocked providers.
2. **End-to-end deterministic assertions**: check expected/allowed actions, context changes or invariance, required and forbidden tool attempts, and health signals using observed metrics. A required tool that was not attempted or verified is not a pass.
3. **Optional LLM-as-a-judge**: evaluate the user-facing generated answer and synthetic context against turn-specific rubrics, using structured verdicts and reason codes. The judge is a separate call; it does not change production flow.

Judge dimensions: correctness, faithfulness, constraints, relevance, completeness, user experience. Verdicts: pass, partial, fail, unverified, not applicable. Critical criteria are tracked separately. The judge cannot verify source-dependent correctness or faithfulness without actual underlying evidence, and marks these unverified. Restricted live/uncertain outputs are not submitted; only consented web-generated evaluation data is eligible. No raw user prompts, replies, context values, source URLs or tool payloads are persisted by the runner's diagnostic artifact. Local review output can optionally display synthetic messages and judgement; protect those logs.

## Historical results supplied during MVP testing

The following are actual user-supplied evaluation artifacts, not reruns made for this documentation. Same 21-turn web-only regression, execution date 2026-12-31, Gemini `gemini-3.6-flash` specialist, OpenAI `gpt-4.1` Concierge and judge, specialist max iter 8, live Maps/FlightAPI disabled.

| Measure | 4C.6 baseline | MVP RC1 | MVP RC2 |
|---|---:|---:|---:|
| Passing turns | 21/21 | 21/21 | 21/21 |
| Deterministic checks passed | 212/212 | 212/212 | 212/212 |
| Judge explicit fail verdicts | 0 | 0 | 0 |
| Critical criterion passes | 16 | 16 | 16 |
| Critical criteria unverified | 12 | 12 | 12 |
| Synthesis fallbacks | 2 | 3 | 3 |
| Production turn time (s, excluding judge) | 564.477 | 548.810 | 497.792 |
| Production reported total tokens | 329,564 | 340,078 | 330,183 |

![Regression metrics](diagrams/evaluation-comparison.svg)

RC2 total wall time including review and overhead: 533.657 seconds; separate judge usage: 64,121 reported tokens / 21 calls; production: 68 reported successful requests. Source-dependent correctness and faithfulness each had 17 unverified dimension ratings (faithfulness non-applicable for four). RC2 partial dimensions included constraints (one), relevance (one), completeness (two) and user experience (two); zero judge fail does not mean every dimension passed.

The three RC1 synthesis problem turns (itinerary, revision and retained hotel follow-up) synthesized in RC2. RC2 fallbacks: family hotels and corrected-destination hotels (missing protected qualification), flight response (new numeric claim rejected). Hotel follow-up remained partially rated for verbosity. The corrected-destination hotel had partial constraints/completeness ratings; inspect the actual response before accepting.

RC2's strict regression comparison against 4C.6 **failed**, with new fallback/synthesis-health signals and judge downgrades. Critical criteria still unverified: 12. A 100% deterministic pass rate is a pass rate for tested assertions, not 100% travel-answer accuracy. No independent factual score, public-beta SLA or proof of readiness is claimed. Reported 11.8% lower production time versus 4C.6 is an observation across stochastic runs, not a causal optimization result. Reported usage may omit failures.

Artifact summary provenance: supplied baseline run `4c6-final-regression`, `mvp-rc1`, `mvp-rc2`; original artifacts exist outside the uploaded repository. This document preserves their aggregate metrics without copying private prompts, raw replies or evidence into Git.

## Reproduce locally

```bash
uv run python -m pytest
uv run python -m scripts.inspect_evaluation_dataset --suite smoke
uv run python -m scripts.run_evaluation --suite smoke --dry-run
uv run python -m scripts.run_evaluation --suite regression --dry-run
```

For a judged web-only regression (real LLM and web calls, potentially charged):

```bash
uv run python -m scripts.run_evaluation \
  --suite regression --label mvp-regression \
  --provider gemini --model gemini-3.6-flash \
  --router-provider openai --router-model gpt-4.1 \
  --max-iter 8 \
  --judge --judge-provider openai --judge-model gpt-4.1 \
  --confirm-judge-data-use --show-judge-review
```

Only set the judge consent flag after checking the permitted data handling. Use the same dataset/model settings/profile and date assumptions when comparing. Artifacts under `artifacts/evaluations/` are local, ignored by Git.

```bash
uv run python -m scripts.compare_evaluations \
  --baseline artifacts/evaluations/BASELINE/evaluation.json \
  --candidate artifacts/evaluations/CANDIDATE/evaluation.json
```

Replace the placeholder directories with actual run names. Review comparator issues, coverage, critical criteria and fallback reasons. Never change timestamps or downgrade quality checks just to make a gate pass.

## Release and future evaluation

Accuracy before performance. Keep a fixed regression suite and add cases from genuine product failures; avoid optimizing exclusively for those prompts. Verify material visa, road access and fare claims against current authorities/operators. Review user-facing quality manually, especially after context changes. Measure p50/p95 latency, tokens and cost separately on representative cases; use identical settings and repeat samples before attributing improvements. Expand coverage with multilingual, domestic, long-haul, varied passport and accessibility cases. Establish human-scored ground truth before claiming factual accuracy.
