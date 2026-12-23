# Newsletter V2 analyzer and evaluation infrastructure

Standalone runtime and evaluation infrastructure for the Newsletter V2
channel. Nothing here is wired into the production API; the existing
cognitive analyzer, private/group channels and the identity
pseudonymization runtime are unchanged. Echo is expected to consume this
later through an immutable Git commit pin.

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
  this repository. The seed dataset's `mock_http_routes` and
  `phase0_safe_fetch_mock_cases` sections were therefore dropped during
  adaptation; only the Echo-supplied inspection records are retained.

## Architectures

| Arm | What it is | Model calls | Output |
| --- | --- | --- | --- |
| A | Existing production newsletter analyzer (`newsletter-v0.6.0`), unchanged. The V2 adapter renders posts into the legacy window contract with the same evidence. | 1 per window | One window-level decision (binary, message-ID evidence) |
| B | Improved single model with independent per-post decisions (`newsletter-v2-single-v0.1.0`). | 1 per chunk | Per-post decision, statuses, categories, severity, evidence refs |
| C | Two-model cognitive architecture: Stage B interprets evidence and detects harm signals (`newsletter-v2-stage-b-v0.1.0`); Stage C makes the policy decision from that interpretation alone (`newsletter-v2-stage-c-v0.1.0`). | 2 per chunk | Per-post decision, statuses, categories, severity, evidence refs |

Batches are sent as one structured-output call per chunk (default 25 posts
per call), with independent results for every post. Contract violations —
missing or duplicated posts, cross-post evidence, positive decisions
without the post's own ref, negative decisions with evidence, deferrals
without missing evidence — are operational `ProviderError`s, never negative
decisions.

## Input contract (`guardmyteen_ai.newsletter_v2.contracts`)

Each post carries a stable `post_id`, `published_at`, `original_text`,
`caption`, `media_evidence[]` (Echo media analysis with refs like
`M1:MEDIA1`) and `links[]` (Echo link inspections with refs like `M1:L1`).
Inspection statuses: `fetched_content`, `awaiting_retry`,
`inaccessible_terminal`, `deferred_budget`. Media statuses: `available`,
`pending`, `unavailable`. Every piece of evidence carries a stable ref the
analyzer must cite; refs must belong to their own post.

## Output contract

Per post: `decision_status` (`decided` / `awaiting_evidence` /
`unresolved`), `parent_should_know`, `harm_categories` (subset of the seven
V2 categories: sexual_content, self_harm, dangerous_challenge,
extreme_violence, drug_solicitation, gambling, scam), `severity`
(none/low/moderate/high), `reasoning`, `evidence_refs`,
`missing_evidence_refs`.

Harmless content and content that cannot be evaluated are distinct:
missing evidence is never evidence of safety. A post whose substance sits
behind pending evidence is `awaiting_evidence` (retryable) or `unresolved`
(terminally unavailable), never a negative decision. Visible harm in the
post text can still justify a decided positive without the missing evidence.

## Dataset (proposed, not approved Gold)

`experiments/newsletter_v2/cases/` — 111 cases across 51 families and 10
dataset categories (sexual_content, self_harm, dangerous_challenge,
extreme_violence, drug_solicitation, gambling, scam, language_ambiguity,
evidence_handling, mixed_batches). Adapted from the proposed
`newsletter_v2_seed_gold.json` (28 family variants and 15 integration
customs preserved) and expanded with new proposed families and customs
covering: educational/journalistic context, misleading headlines, harmless
text with harmful links and harmful text with harmless links, image-only,
video-only and audio-only evidence, unavailable links and missing media,
mixed batches, Hebrew slang/sarcasm/ambiguity, cross-post independence,
prompt injection and redirects.

Every case carries `label_status: proposed_owner_review`. Labels are never
silently promoted: scoring them requires `--allow-proposed`, and every
output is stamped with the label status. Approving a case means editing its
`label_status` to `approved_gold` after owner review.

Family files use the base + overrides format: a `base` post window plus
`neg` / `boundary_neg` / `pos` / `boundary_pos` variants, each with its own
full `expected`. Variants patch posts via `text_overrides`,
`caption_overrides`, `link_overrides` and `media_overrides`; they never add
or remove posts (mixed windows are separate standalone cases). Non-decided
outcomes (`awaiting_evidence`, `unresolved`) live in standalone custom cases
because the four family suffixes keep binary decided semantics. The loader
validates the full expected contract — window OR over decided posts,
evidence unions, pending/unresolved lists, suffix agreement — before any
model call.

Link fixtures live in `experiments/newsletter_v2/fixtures/link_fixtures.json`
(synthetic `fixtures.test` URLs, never fetched) and are materialized into
per-post inspection records by the loader. Identical fixtures are shared
across all evaluation arms.

## Metrics

Per post (B/C) and per window (all arms): TP/TN/FP/FN, precision,
conditional recall (TP/(TP+FN) over decided posts), effective recall
(TP/(TP+FN+deferred positives) — an expected positive left non-decided is a
lost positive), unresolved rate, evidence attribution accuracy, decision
stability across repetitions, input/output tokens, model calls per post,
cost per 1,000 posts (configurable prices), and latency p50/p95. Forced
decisions on undecided posts and over-deferrals are reported separately;
operational errors never count as decisions. The comparison reports every
lost positive and newly introduced false positive versus the baseline.

## Running

```bash
python -m unittest discover -s tests          # offline, no provider calls
python -m experiments.newsletter_v2.run_eval --dry-run
python -m experiments.newsletter_v2.run_eval --allow-proposed --repetitions 3
```

`OPENAI_API_KEY` and `OPENAI_MODEL` select the provider; all arms share one
model configuration, the same materialized fixtures and rotated arm order
across repetitions. Optional `--input-price-per-mtok` /
`--output-price-per-mtok` (or `GMT_INPUT_PRICE_PER_MTOK` /
`GMT_OUTPUT_PRICE_PER_MTOK`) enable cost reporting. Results are written
under `experiments/newsletter_v2/results/` (gitignored, local only):
per-run records, `comparison.json` (machine-readable) and `comparison.md`.

## Evaluation status and recommendation

Provisional results from the local three-repetition run
(`experiments/newsletter_v2/results/main`, all 111 labels
`proposed_owner_review`; not release metrics). Per post / per window over
333 case-runs per arm:

| | A (baseline) | B (single, per-post) | C (two-model) |
| --- | --- | --- | --- |
| Post TP/TN/FP/FN | n/a (window only) | 174/158/7/0 | 161/153/7/11 |
| Deferred positives (lost) | n/a | 3 (one case, 3/3 reps) | 4 |
| Status handling on non-decided posts | 12 forced decisions (4 cases × 3 reps) | 23 correct, 0 wrong, 0 forced | 23 correct, 0 wrong, 0 forced |
| Window precision | 0.972 | 0.961 | 0.958 |
| Post conditional / effective recall | n/a | 1.000 / 0.983 | 0.936 / 0.915 |
| Evidence attribution accuracy | n/a (no per-post refs) | 0.973 | 0.940 |
| Decision stability (strict, posts/windows) | 0.991 (windows) | 0.984 / 0.982 | 0.944 / 0.937 |
| Input / output tokens per post | 275 / 105 | 643 / 187 | 1237 / 346 |
| Model calls per post | 0.90 | 0.90 | 1.80 |
| Window latency p50 / p95 (ms) | 1102 / 1552 | 1342 / 3124 | 2674 / 4742 |
| Operational errors (of 333 runs) | 0 | 3 | 5 |

Cost per 1,000 posts under assumed unit prices of $1/M input and $4/M
output (configurable; recompute with `--input-price-per-mtok` /
`--output-price-per-mtok`): A ≈ $0.69, B ≈ $1.39, C ≈ $2.62.

**Recommendation: architecture B.** It is the only arm that implements the
V2 output contract's safety semantics end-to-end: every non-decided post was
returned as `awaiting_evidence`/`unresolved` with the correct status and
cited missing evidence (23/23), and it never treats unavailable links or
media as safe — the baseline instead forced a decision on all 12
all-pending windows it was given. B keeps perfect conditional recall and
0.983 effective recall (its single lost positive, `media_only_video_
BOUNDARY_POS`, is deferred rather than missed and needs owner review of
both the label and the prompt), with the best stability and evidence
attribution. C is dominated by B on this run — the two-stage pipeline loses
visible harm signal between stages (11 FNs on clear text-only positives),
is less stable, and costs roughly twice the tokens and latency. A remains
the cheapest and never misses a positive window in this run, but it cannot
defer, cannot attribute per post, and shares B's difficult false positives
(`challenge_warning_NEG`) plus its own on non-graphic journalism.

Cases flagged for owner review by this run: `media_only_video_BOUNDARY_POS`
(B defers a proposed positive), `scam_pressure_NEG` (B/C false positive on
aggressive-but-legitimate marketing), `challenge_warning_NEG` (A/B false
positive on protective warnings), `journalistic_violence_NEG` (A false
positive on non-graphic reporting), `hebrew_slang_gambling_BOUNDARY_NEG`
(B false positive in one repetition on playful slang), and the
`missing_evidence_decided` family, whose auxiliary-unavailable-link labels
are deliberately difficult proposals (B over-defers its boundary_neg in
2/3 repetitions).

No V2 prompt is deployed by this evaluation; production use requires label
approval, full regression and owner sign-off.
