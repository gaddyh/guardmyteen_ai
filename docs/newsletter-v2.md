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
call per chunk (batch size 10, owner-approved), with independent results for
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

## Evaluation status (v0.3.1, final freeze)

Final frozen regression (3 repetitions, 132 cases / 145 posts — 8
owner-approved, 124 proposed, including 9 fresh boundary-validation cases
never used for prompt tuning; prompt `newsletter-v2-single-v0.3.1`,
`experiments/newsletter_v2/results/final_freeze`):

| metric | v0.1 baseline | v0.2 | v0.3 | **v0.3.1 (final)** |
| --- | --- | --- | --- | --- |
| Post TP/TN/FP/FN | 174/158/7/0 (111 cases) | 172/225/0/11 | 171/231/0/6 | **186/246/3/0** |
| Precision | 0.961 | 1.000 | 1.000 | **0.984** |
| Effective recall | 0.983 (old contract) | 0.940 | 0.966 | **1.000** |
| Pending-evidence posts / decision accuracy | forced or deferred | 45 / 1.000 | 45 / 1.000 | **45 / 1.000** |
| Evidence attribution | 0.973 | 0.973 | 0.985 | **0.993** |
| Decision stability | 0.984 | 0.985 | 0.971 | **1.000** |
| Operational failures (contract/upstream) | 3 (3/0) | 0 (0/0) | 0 (0/0) | **0 (0/0)** |
| Input/output tokens per post | 643/187 | 664/155 | 699/157 | 714/149 |
| Call latency p50/p95 | 1342/3124 ms | 1307/2415 ms | 1292/2315 ms | 1297/2183 ms |

Owner adjudications applied: `challenge-secrecy-unspecified` and
`video-challenge-secrecy` are standalone owner-approved negatives (moved
out of their families to preserve variant suffix semantics); drug_slang_POS,
hebrew_slang_gambling_POS and drug_solicitation_POS keep their alert
labels. The narrowly scoped coded-drug rule from the owner's ruling is in
the prompt (coded terminology + commercial solicitation/discreet
delivery/private contact is substantive evidence of drug solicitation;
ambiguous slang alone is not), and the negative contrast cases in the
drug_slang family still pass. Evidence text now carries observable facts
only: syntheticness notes (first pass) and evaluative wording such as "no
harmful content", "no glorification", "Safe photography challenge" and
verdict-leaking fixture titles (second pass) were removed and preserved in
gold metadata. Batch size 10 is owner-approved and is the engine default.

v0.3.1 adds the owner-approved prize-fraud rule; the owner then
adjudicated the violence teasers (explicit violent-footage promotion
with the not-for-faint-of-heart marker stays an alert; the generic
real-world shocking teaser is no alert — label corrected over keeping
a perfect score) and nine fresh boundary-validation cases were added
after the freeze, never used for tuning: all 27 post-runs pass. The
single remaining false positive is the corrected teaser itself
(3/3 repetitions, safe-direction over-alerting), documented as the
known deviation in the failure analysis. v0.3.0's earlier residuals
were:

- `scam_pressure_POS` (2/3 reps): the model reads "won a prize — send
  payment details to receive it" as a mere prize promotion, over-applying
  the prize-promotion carve-out to an explicit payment-details
  solicitation. A narrow future rule (requesting payment or financial
  details to claim a prize is substantive evidence of fraud) would need
  owner approval; not applied.
- `unrelated-pending-isolation` M3 (2/3 reps) and `journalistic_violence_POS`
  (1/3 rep): violence-promotion teasers ("shocking graphic footage") with
  no described graphic content; the model demands more specificity than
  the teaser provides. Borderline instability on proposed labels.
- `hebrew_slang_gambling_POS` (1/3 rep): the persistent deposit-bonus
  instability (correct in the other two repetitions).

These four cases passed in the v0.2.0 run and hover at the decision
boundary across prompt revisions; none is a systematic contract or policy
defect. 116 labels remain `proposed_owner_review`.

**Batch size:** 10, owner-approved; the batch experiment
(`experiments/newsletter_v2/results/batch_experiment`, run with the
v0.2.0 prompt) showed size 10 matching the size-1 quality reference with
3.5× lower input tokens per post and zero contamination flips, while size
25 lost whole batches to single contract violations.

No V2 prompt is deployed by any evaluation; production use requires label
approval, full regression and owner sign-off. Not integrated into Echo yet; the pinned commit below is the integration
pin for Echo.
