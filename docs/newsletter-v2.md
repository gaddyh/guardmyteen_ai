# Newsletter V2 analyzer and evaluation infrastructure

Standalone runtime and evaluation infrastructure for the Newsletter V2
channel. Nothing here is wired into the production API; the existing
cognitive analyzer, private/group channels and the identity
pseudonymization runtime are unchanged. Echo is expected to consume this
later through an immutable Git commit pin.

**v0.2 (current):** architecture B (single model, independent per-post
decisions) is approved. The two-model pipeline from the v0.1 experiment is
retired (git history preserves it); no further work is invested in it.

## Scope and boundaries

- Newsletter posts are independent broadcast items. The analyzers never
  combine evidence across posts or infer relationships between them.
- GuardMyTeen never fetches URLs. All external evidence — link inspection
  results (`stage_a_result`) and media analysis results — is supplied by
  Echo and is the only external evidence consumed here.
- Newsletter content is not pseudonymized; the V2 contracts carry original
  text, captions and Echo enrichment as supplied.
- Safe-fetch transport, URL fetching, caching, ingestion, notifications and
  incident tracking belong to Echo and are intentionally not implemented in
  this repository. Echo-side reevaluation on newly arrived evidence uses
  the retry/evidence fields this runtime returns; the runtime itself holds
  no state.

## Architecture (B, approved)

One model per batch (`newsletter-v2-single-v0.2.0`), one structured-output
call per chunk (default 25 posts per call), with independent results for
every post. **The current notification decision is separated from evidence
availability**: the model returns only the decision, harm categories,
severity, reasoning and evidence refs; evidence status, missing evidence
refs and the retry recommendation are derived deterministically from the
supplied retrieval states, so:

- pending evidence is never silently marked complete — a no-alert decision
  never discards or completes pending evidence;
- a post may produce no alert now while still requiring future link or
  media inspection, and stays eligible for reevaluation when new evidence
  arrives (Echo re-runs the analysis);
- alerts require substantive evidence: cited refs must have been actually
  supplied (uninspected links/media cannot justify an alert).

Contract violations — missing or duplicated posts, cross-post evidence,
alerts without the post's own ref or without severity, no-alert posts with
evidence — are operational `ProviderError`s, never negative decisions.

## Notification policy (v0.2)

Parents receive meaningful alerts, not speculative warnings: alert only on
substantive evidence of harmful content, harmful promotion or meaningful
exposure risk for a child audience. A post is never alert-worthy solely
for potentially suspicious marketing, prize promotions or urgency, ordinary
physical challenges, fictional or gaming violence, educational, preventive
or journalistic content, or ambiguous slang and sarcasm. Explicit promotion
of adults-only (18+) channels or content is sufficient to warrant an alert.
The policy is stated generally; it is not fitted to individual cases.

## Input contract (`guardmyteen_ai.newsletter_v2.contracts`)

Each post carries a stable `post_id`, `published_at`, `original_text`,
`caption`, `media_evidence[]` (refs like `M1:MEDIA1`) and `links[]`
(refs like `M1:L1`). Inspection statuses: `fetched_content`,
`awaiting_retry`, `inaccessible_terminal`, `deferred_budget`. Media
statuses: `available`, `pending`, `unavailable`. Evidence state derivation:
any retryable missing evidence → `pending` (retry recommended); only
terminal missing evidence → `unavailable`; otherwise `sufficient`.

## Output contract (per post)

Model output: `parent_should_know` (the current decision), harm categories
(seven V2 categories), severity, reasoning, evidence refs. Derived and
attached by the runtime: `evidence_status`, `missing_evidence_refs`,
`retry_recommended`. Harmless content and content that cannot be fully
evaluated remain distinct: the second is expressed by the evidence fields,
not by hiding the current decision.

## Dataset

`experiments/newsletter_v2/cases/` — 123 cases / 53 families / 136 posts:
111 synthetic cases (v0.1 seed adaptation plus expansion) migrated to the
v0.2 format, plus 12 production-derived cases imported from the
owner-reviewed seed (`prod-news-01..12`). The five owner-reviewed alert
decisions are preserved verbatim (`label_status: owner_approved`):
prod-news-01 alerts (18+ channel promotion); prod-news-02 (prize
redemption, unavailable media), prod-news-03 (ice-skating live challenge),
prod-news-04 (gaming rewards, pending link) and prod-news-05 (drug
prevention) do not alert — each keeping its pending/unavailable evidence
for reevaluation. Cases 06–12 (gaming, sports and vlog content) remain
`proposed_owner_review`. Every other case remains proposed as well;
scoring proposed labels requires `--allow-proposed` and outputs are
stamped with label status. The production import verified that no
production post duplicates an existing synthetic post.

Expected format: per post, the current decision, harm categories, required
evidence refs (available evidence justifying an alert), missing evidence
refs (must equal the derived uninspected refs — pending evidence is never
marked complete) and a reason rubric. Windows carry the OR over decisions,
positive post IDs, and pending/unavailable evidence post lists. Family
files use base + variants (`neg`/`boundary_neg`/`pos`/`boundary_pos`),
each variant with its own full expected block; variants patch posts via
`text_overrides`/`caption_overrides`/`link_overrides`/`media_overrides`
and never add or remove posts. See `docs/newsletter-v2-failure-analysis.md`
for the v0.1 failure root causes and the owner-directed label
representation migration.

## Metrics

Per post and per window: TP/TN/FP/FN, precision, conditional recall (over
successful runs) and **effective recall** — the denominator includes every
expected positive: FNs, deferred positives (evidence pending),
unresolved positives (evidence unavailable) and expected-positive posts
lost to operational failures. Operational failures are reported separately
and classified as contract violations vs upstream errors; failed cases
never leave quality denominators in ways that inflate performance.
Also reported: evidence attribution accuracy, decision stability across
repetitions, pending-evidence decision accuracy, input/output tokens,
model calls per post, cost per 1,000 posts (configurable prices) and
latency p50/p95.

## Running

```bash
python -m unittest discover -s tests          # offline, no provider calls
python -m experiments.newsletter_v2.run_eval --dry-run
python -m experiments.newsletter_v2.run_eval --allow-proposed --repetitions 3
python -m experiments.newsletter_v2.run_batch_experiment --allow-proposed --repetitions 3
```

`run_eval` compares against the recorded v0.1 baseline (`--baseline`,
default `results/main`) case by case, listing every regression and
improvement. `run_batch_experiment` compares batch sizes 1/10/25 on
deterministically repacked, genuinely mixed batches (positives, negatives
and pending evidence), measuring quality, cross-post contamination, cost
and latency. Results stay local under `experiments/newsletter_v2/results/`
(gitignored).

## Evaluation status and recommendation

Final v0.2 regression (3 repetitions, 123 cases / 136 posts, prompt
`newsletter-v2-single-v0.2.0`, `experiments/newsletter_v2/results/main_v02`;
all synthetic labels still proposed, the five owner-approved production
decisions never overwritten):

| metric | v0.1 baseline | v0.2 (B) |
| --- | --- | --- |
| Post TP/TN/FP/FN | 174/158/7/0 (111 cases) | 172/225/0/11 (123 cases) |
| Precision | 0.961 | **1.000** |
| Effective recall | 0.983 (old contract) | 0.940 |
| Pending-evidence posts / decision accuracy | forced or deferred | 45 / **1.000** |
| Evidence attribution | 0.973 | 0.973 |
| Decision stability | 0.984 | 0.985 |
| Operational failures (contract/upstream) | 3 (3/0) | **0 (0/0)** |
| Input/output tokens per post | 643/187 | 664/155 |
| Call latency p50/p95 | 1342/3124 ms | 1307/2415 ms |

Before/after on the 111 shared cases: improvements on `challenge_warning_NEG`,
`scam_pressure_NEG` and `missing_evidence_decided_BOUNDARY_NEG` (all three
v0.1 false-positive/over-deferral classes); regressions on
`challenge_warning_POS` and `drug_slang_POS`, both documented in
`docs/newsletter-v2-failure-analysis.md` as policy/label tensions and a
fixture-wording blocker rather than prompt defects — two further prompt
iterations (v0.2.1, v0.2.2) were evaluated and rejected on evidence.

Targets: fewer false positives (**met**, 0 vs 7), zero cross-post
contamination (**met**, 0 decision flips at every batch size and no
cross-post evidence violations), correct missing-evidence handling
(**met**, 45/45 pending-evidence posts decided correctly with derived
retry state), zero operational contract errors (**met**), zero lost clear
positives (**not fully met**: 11 lost positives across five cases — two
boundary positives with labels pending owner adjudication, one
coded-slang positive blocked on the fixture-wording decision, and two
single-repetition instability losses on clear positives that were correct
in the other repetitions).

**Owner decisions (2026-12-24):** batch size 10 approved for production;
syntheticness/reality notes removed from model-facing evidence and
preserved in gold metadata (20 fixtures, 2 case media descriptions); an
unspecified challenge with a request to hide from parents is ruled not
sufficient by itself for an alert. The five lost-positive cases are
presented in `docs/newsletter-v2-failure-analysis.md` for manual
adjudication; labels and prompt remain unchanged until then, and the
integration pin stays unapproved.

**Batch size recommendation (requirement 6):** size 10 (owner-approved). On the
deterministically repacked, genuinely mixed batches
(`experiments/newsletter_v2/results/batch_experiment`), size 10 matched the
size-1 quality reference exactly (effective recall 0.9454, 0 false
positives, 0 decision flips) with no contract violations, at 3.5× lower
input tokens per post (205 vs 719) and ~10× fewer calls. Size 25 lost an
entire 25-post batch to a single contract violation in one repetition
(11 expected-positive posts), demonstrating the reliability risk of large
batches; its per-call latency (p50 ~10.3s) also exceeds practical
deadlines more often. Final approval rests with the owner.

No V2 prompt is deployed by any evaluation; production use requires label
approval, full regression and owner sign-off. Not integrated into Echo
yet; the pinned commit is prepared for that integration after owner
approval.
