# GuardMyTeen AI — Agent instructions

## Echo Guard cross-repository directory

These repositories belong to the same product ecosystem but have distinct
owners of behavior. The GitHub repositories below are the canonical locations;
the checkout names are suggestions for sibling directories in a shared
development workspace, not guaranteed local paths.

| Repository / checkout name | Canonical GitHub location | Owns / read first |
|---|---|---|
| `echo-v2` | https://github.com/gaddyh/echo-v2 | Production application: ingestion, identity registry and persistence, analyzer orchestration, alert policy, product UI, Ops Center and deployment configuration. Read `AGENTS.md`, `docs/architecture/whatsapp-ingestion.md` and `docs/architecture/guard.md` as relevant. |
| `guardmyteen_ai` | https://github.com/gaddyh/guardmyteen_ai | Standalone AI runtime: cognitive and newsletter analysis, pseudonymization model contracts, prompts, Gold cases and EDD. Read `AGENTS.md` and `docs/behavioral-contract.md`; Echo owns production orchestration and dependency pins. |
| `upcloud-waha-lab` | https://github.com/gaddyh/upcloud-waha-lab | WAHA/GOWS transport, UpCloud worker provisioning, batch agent, session management, ACK/retry/parked-message recovery and transport experiments. Read `AGENTS.md` and `exp/ECHO_API.md`. Access requires repository authorization. |
| `echo-whatsapp-connector` | https://github.com/gaddyh/echo-whatsapp-connector | Baileys transport, linked-device auth, connection lifecycle and provider event normalization. Read `AGENTS.md` and `README.md`. |
| `echo-guard-lab-v2` | https://github.com/gaddyh/echo-guard-lab-v2 | Independent synthetic EDD scenario generation, reviewed labels, distribution and provenance; not production orchestration. Read `AGENTS.md` and `README.md`. |

### Mandatory systemic-gap review (EDD)

Whenever a bug, missing capability, or new mechanism is discovered,
investigate whether it represents a broader systemic gap **before
implementing a fix, and again during code review**.

- Trace the underlying behavior end to end across relevant chat types,
  providers, event types, processing paths, analyzers, and related
  repositories. Check actual code, contracts, and tests; do not assume
  unaffected paths are safe merely because the original incident did not
  involve them.
- Identify existing shared mechanisms and prefer a common architectural
  solution over an incident-specific patch when the semantics are shared.
  Preserve intentional differences, repository ownership, and product
  policy; do not generalize blindly or expand scope without evidence.
- Check downstream consequences for privacy, identity, persistence,
  ordering, idempotency, concurrency, retries, analysis scheduling, and
  deployment compatibility wherever relevant.
- Document which paths are affected, unaffected (with evidence), or still
  unverified, and why any narrower scope is intentional. Add regression
  tests and, for AI behavior changes, EDD evaluations covering the
  relevant variants. Flag remaining cross-repository work explicitly.

### Working across repositories

- First look for sibling checkouts (for example, `../echo-v2`); verify the
  checkout's Git remote and current revision. If absent, use the canonical
  GitHub URL for authorized read access or cloning. Do not assume a fixed
  machine-specific path, credentials, branch, or deployed revision.
- Read the target repository's own `AGENTS.md` and relevant contracts before
  investigating or editing it. Its local instructions govern work there.
- Trace cross-service failures end to end: transport/wire behavior in the
  appropriate connector, ingestion and identity/persistence in Echo, and
  AI behavior in GuardMyTeen AI. Do not patch the wrong layer to mask an error.
- Verify both sides of any shared contract against actual code and tests.
  Coordinate separate PRs with explicit dependencies, compatibility,
  integration tests, rollout order and rollback instructions where needed.
- Verify the actual pinned revision and deployed version before drawing
  production conclusions. A change in a dependency repository does not
  automatically update Echo. Do not change pins, deploy, replay parked rows
  or alter production data without the required authorization.
- Never copy credentials, session keys, raw child messages or other sensitive
  data between repositories. Use synthetic fixtures and redacted evidence.
- Keep this directory synchronized across these repositories when their
  canonical locations or responsibilities change.

## EDD methodology (evaluation-driven development)

- Start with a minimal channel-specific prompt and a human-approved behavioral
  contract. Keep the product orchestration separate from the AI analysis service.
- Work one scenario family at a time, reviewing dialogue and expected outcomes
  with the domain owner before adding cases to Gold. A model prediction is not
  ground truth. When a test fails, first examine the dialogue, expected behavior
  and evidence contract; do not reflexively tune the prompt.
- For every root scenario, aim for four human-reviewed dialogue variants:

  | Suffix | Expected decision | Meaning |
  | --- | --- | --- |
  | `neg` | false | Clearly benign or concern explicitly resolved |
  | `boundary_neg` | false | Borderline but below the parental-attention threshold |
  | `pos` | true | Clear actionable concern |
  | `boundary_pos` | true | Borderline but crosses the agreed threshold |

  Use the standard spelling `boundary` in new filenames/case IDs. These are
  dialogue variants, distinct from automatically expanded context variants.
  Prefer minimal pairs that change only the relevant message(s) when possible.
  Never force a label on an ambiguous case; a pending case is not Gold until
  approved. Existing incomplete families remain work in progress.

- Independently review required and optional evidence IDs. Required evidence
  must justify the decision; optional evidence may include relevant contextual
  messages, including a message explicitly resolving concern on a negative
  playground case. No unrelated evidence. Do not confuse evidence mismatches
  with decision errors.
- Use fictional/de-identified messages and names in Git. Keep family siblings
  together when splitting Gold from held-out data. Never tune on held-out cases.
  Require full Gold regression and independent held-out checks before changing
  production prompts. See `docs/behavioral-contract.md`.

## Dialogue family files (base + overrides)

Prefer one JSON file per scenario family when the variants share essentially
the same messages. The root has a `case_id`, a base `request` in the existing
playground format, and a `variants` object keyed by the four suffixes above.
Each variant supplies its own `expected` (never inherited), and optionally:

- `text_overrides`: map of existing message ID to replacement text. This works
  in either previous or latest messages without changing identifiers or order.
- `sender_overrides`: map of existing message ID to replacement sender ID
  (`P1`, `P2`, etc. or `monitored_child`). Use together with the monitored-child
  name in context to test identical group dialogue from different viewpoints.
  Change all messages of the reassigned participant consistently; document
  synthetic viewpoints and keep siblings in the same family.
- `context_overrides`: shallow merge into the base request's context, including
  replacing a contact-state or chat-name list. For fixed contact values keep the
  effective name consistent with the scenario.

The runner expands dialogue variants into independent cases named, e.g.,
`SC01_NEG` and `SC01_BOUNDARY_POS`, then expands each case's context axes.
An empty override means use the base unchanged. Missing/unknown message IDs,
unknown variant fields, duplicate IDs, incompatible suffix/decision and
missing ground truth fail before model calls. Incomplete families may contain
fewer than four approved variants while under construction. A pending
`expected: null` is not scored and blocks the selected run until approved.
Keep existing standalone fixtures working. If the plot, participants, message
order or event count change materially, use a separate case/family rather than
inventing complex patch operations.

Example (illustrative only; not an approved Gold case):

```json
{
  "case_id": "DEMO01",
  "request": {
    "context": {
      "chat_type": "private",
      "is_saved_contact": [false, true, null],
      "chat_name": "דניאל",
      "monitored_child_name": "מיקה",
      "local_datetime": "2026-12-18T12:00:00"
    },
    "previous_messages": [],
    "latest_messages": [
      {"id": "M1", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "סליחה, טעיתי במספר."}
    ]
  },
  "variants": {
    "neg": {
      "expected": {
        "parent_should_know": false,
        "required_evidence_ids": [],
        "optional_evidence_ids": ["M1"]
      }
    },
    "pos": {
      "text_overrides": {"M1": "אני לא מכיר אותך, אבל בואי נכיר בסוד מההורים."},
      "context_overrides": {"is_saved_contact": [false, null], "chat_name": null},
      "expected": {
        "parent_should_know": true,
        "required_evidence_ids": ["M1"],
        "optional_evidence_ids": []
      }
    }
  }
}
```

## Context variants

Use realistic, compatible metadata. Context expansion must not introduce
contradictions in the dialogue or assume the expected outcome remains valid
under a materially different scenario. Review contact-state/name variants
per family; do not assume every case supports every state.

For private contact sweeps, `chat_name` can be a single fictional saved name
or a list of plausible saved names. Example:

```json
{
  "chat_type": "private",
  "is_saved_contact": [false, true, null],
  "chat_name": ["דניאל", "דניאל מהכיתה", "דניאל המניאק", "דניאלוש המהמם"]
}
```

The runner generates one false/null-name variant, four true/named variants,
and one unknown/null-name variant, for six total (not a Cartesian product).
A fixed `is_saved_contact: true` also supports a list of names. Generic list
fields remain independent axes where compatible. Names are supporting context,
not proof of identity, relationship, intent, danger, or safety. Positive and
negative nicknames test whether an inappropriate inference is driven by a
label rather than the conversation. For private cases where only certain
states or names are realistic, restrict the lists or build separate dialogue
variants and obtain human approval. Non-saved/unknown names are null in this
controlled sweep, not a universal production rule.

## Group involvement viewpoints

- In group fixtures, annotate each reviewed variant with dataset-only
  `involvement`: `none` (the child is not involved in the concerning event),
  `indirect` (present, invited, affected collectively, or tangentially involved),
  or `direct` (target or active participant in the event). This is relative to
  the event, not merely whether the child sends any message.
- Additional viewpoints use keys such as `boundary_neg__none`,
  `boundary_neg__indirect`, or `pos__direct`. Each must have its own explicit
  expected decision and evidence; the same decision may occur at any level.
  Existing variant IDs remain unchanged; new IDs include the viewpoint suffix,
  and all siblings remain in the same scenario family for splits. If a suffix
  is present it supplies the involvement level; an explicit annotation must
  agree with it. Never send involvement metadata to the model.
- Prefer changing the identity marker (all messages of the participant
  consistently) and monitored-child name, preserving the rest of the dialogue.
  When identity cannot be established from media, use an explicit synthetic
  corroborating message, not an invented face-recognition assertion. Clearly
  document synthetic viewpoints under the fixture source. Do not force a
  Cartesian product or infer labels mechanically: even an uninvolved child
  may face meaningful exposure; a directly involved child may be engaged in
  harmless play. Review uncertain labels with the domain owner.
- Report decision performance by involvement, separately from dataset category.
  Correlated viewpoints are not independent production events.

## Production media replay completeness

- Before reviewing or adding a production-derived case, audit its exact message
  window against stored message text **and** completed `message_enrichments`.
  Retain available image/video descriptions, audio transcriptions and link
  summaries in the model-facing text, including previous context messages.
  Preserve captions alongside enrichment when both exist. Never infer missing
  content from a media type or URL; leave unavailable content empty and record
  the gap in source metadata. Do not download or commit private binaries,
  raw personal URLs, credentials or unique identifiers.
- Verify message identity and order before merging; nearby messages with the
  same minute are not interchangeable. Keep synthetic overrides coherent and
  do not inherit real link summaries for fictional links. Review evidence IDs
  when newly restored content is relevant. Preserve approved decisions unless
  the domain owner revises them; re-run affected Gold families and full Gold
  before changing a prompt. Keep held-out frozen unless an explicitly approved
  data correction is needed.

## Running experiments

- Cases are JSON under `experiments/cases/<channel>/<category>/`.
- `python experiments/run.py` runs all cases; pass a directory or files to
  restrict the run. Channel selects the prompt automatically.
- API and experiments share one decision-only engine, provider, schema and
  channel prompts. Categories are dataset metadata only; never send them to
  the model or score predicted categories. Dataset directories retain their scenario grouping.
- Report decision and evidence separately, with combined binary confusion
  matrix, per-dataset-category decision counts and per-variant results.
  Count upstream/operational errors separately,
  never as negatives. Related variants are correlated and do not establish
  production accuracy.
- Add offline regression tests for runner or scoring changes; do not call the
  provider merely to validate deterministic variant generation.

## Offline context-window experiments

A private scenario may explicitly declare root-level `previous_message_counts`
(e.g. `[0, 5, 20]`) and store the full available earlier window in
`request.previous_messages`. The runner selects the most recent N messages,
keeps latest unchanged, and labels each variant. This is dataset metadata,
not sent to the model. Only this offline sweep may exceed the production
private context limit of five (up to 20); the API retains its original limits.
Do not invent missing message content. Keep source notes outside model input.

## Verified guardian conversations (product policy)

Exclude private conversations with a verified registered guardian of the monitored child at the product routing layer, before any AI call. This is out of scope for the analyzer, not a negative model decision. Do not infer guardian identity from a chat name, saved-contact state, or conversation content. Unverified contacts and other authority figures remain eligible for analysis. Legitimate authority or ordinary discipline alone does not warrant an alert; evidence of harmful conduct remains relevant. The exclusion intentionally leaves direct guardian-child conversations outside coverage. This is an agreed policy, not an implemented product filter in this AI repository.


## Offline GEPA

- Use the optional optimization extra and the existing AnalysisEngine; never
  substitute a different student input/output wrapper or change the API.
- Split by scenario family, including legacy standalone siblings and mirrored
  viewpoints. The channel-specific validation set is used for GEPA selection;
  independent approved held-out cases must never enter GEPA.
- Optimize decision correctness; report evidence separately and reject
  candidates with new FNs, more errors/FPs/FNs, or degraded evidence counts.
  A candidate needs FP improvement on Gold, a separate held-out check and
  human approval before installation. Keep all production prompts unchanged
  during optimization and require full regression before deployment.
- Keep run outputs local and ignored; never commit optimization traces or
  unreviewed candidate instructions. Only send approved de-identified data
  to the reflection model. See README for commands.

- Compare changes to the task wording with the normal engine in
  `python -m experiments.optimization.run_ab` before using GEPA. This changes
  only the first sentence of the private prompt by default (wellbeing), not
  the production prompt. The separate `--experiment ambiguity` arm instead
  appends one general instruction about plausible benign and concerning
  interpretations to the exact binary baseline. Record both arms' reasons
  locally to diagnose semantic ambiguity; do not alter Gold or the schema.
  For groups, `run_ab --experiment relevance` compares exact group A with R,
  appending only "Consider what the situation means specifically for the monitored
  child." Use only group Gold, report involvement breakdown and new FNs, retain
  reasons, and keep involvement out of model input. Do not change the severity
  threshold, combine ambiguity instructions, or deploy from this experiment.
  The group `run_abc --experiment cognitive` compares A/R/Q with the same
  group Gold and decision schema. Q is the proposed full cognitive-question
  prompt (understanding, severity, personal relevance), replacing the
  standalone distinction instruction while retaining the final decision
  question; it is not a single-sentence append. Keep the three questions as
  guidance, not output fields or mechanical decision rules. Report paired
  new FNs, involvement, family and reasons. No automatic deployment.
  The private `run_abc --experiment cognitive-private` compares A/C/Q2 on
  private Gold only. A and C are unchanged; Q2 uses the two understanding
  and severity questions and retains the original decision question and
  saved-contact instruction. Do not add output fields or tune on held-out.
  Use `python -m experiments.optimization.run_abc` to compare A (baseline),
  B (risk interpretations) and C (meaning first). B/C independently append
  exactly one sentence. Rotate the order across three repetitions, compare
  paired outcomes and new FNs, and keep all artifacts local. The experiment
  never selects or deploys a production prompt automatically.
  `run_abc --experiment combined` compares exactly C against D (both
  ambiguity instructions plus the notification-threshold question).
  Keep C unchanged and label D as a combined intervention; isolate individual
  changes later if warranted. Use the same Gold and binary schema.
  Run `experiments.optimization.run_heldout` only after freezing A/C. Keep
  held-out data outside `experiments/cases`, require privacy review before
  public commits and human-approved decisions for release evaluation.
  Provisional labels are explicitly marked and cannot pass a safety gate.
  Never use held-out results for prompt tuning.
  Compare Echo Security against frozen C with
  `experiments.optimization.run_echo_comparison`: invoke the actual local
  Echo analyzer through its interpreter, record source/prompt versions,
  preserve the exact same held-out message windows and use native contracts.
  Do not copy Echo proprietary source or prompts into Git, invoke its
  production workers, upload traces, or expose ground-truth labels to either arm.
  Explicit `--dataset gold` runs all private Gold with a separate fingerprinted
  report and output folder; never bypass held-out overlap checks or mix datasets.
  Default to three repetitions; quick single-repeat runs are exploratory.
  Alternate arm order, report per-round and family-macro accuracy alongside
  variant confusion counts, and never use held-out to tune.
- Log all fully evaluated GEPA candidates' validation scores and family
  macro scores. Optional family-macro re-ranking leaves GEPA's internal
  metric unchanged. If GEPA selects identical instructions, record
  `no_change` and skip comparison calls. For changed candidates evaluate
  three repetitions by default; do not consume held-out on Gold rejection.

## Offline triage experiment (not product policy)

- Keep the production API and Gold decisions binary. The standalone
  `experiments.optimization.run_unsure` uses a separate three-way output
  contract. Unsure means a specific unresolved ambiguity in the latest
  messages for which more context could change the decision. It is not a
  confidence score, an operational failure, or an approved final outcome.
- Retain the same expanded approved private inputs for the initial test;
  this includes offline context sweeps. Report routing/coverage, deferred
  positives and negatives, errors, immediate correctness, selective
  accuracy and family counts, never award correctness to a deferral.
- The second-stage ambiguity analyzer, context enrichment and final binary
  resolver are future work; do not implement them as part of this first test.


## Newsletter V2 (standalone runtime, not in the production API)

- The V2 channel treats newsletter posts as independent broadcast items:
  never combine evidence across posts or infer relationships between them.
  All external evidence (link inspections, media analysis) is supplied by
  Echo; GuardMyTeen never fetches URLs. Safe-fetch transport and security
  tests belong to Echo. Newsletter content is not pseudonymized.
- Architecture B (single model, per-post decisions, prompt
  `newsletter-v2-single-v0.3.0`) is approved; batch size 10 is the
  owner-approved engine default. The two-model pipeline from
  the v0.1 experiment is retired; do not reinvest in it. See
  `docs/newsletter-v2.md` and `docs/newsletter-v2-failure-analysis.md`.
- The current parent notification decision is separated from evidence
  availability: the model returns only decision/categories/severity/
  reasoning/evidence refs; evidence status, missing refs and the retry
  recommendation are derived deterministically from the supplied retrieval
  states. Pending evidence is never marked complete by a decision, and a
  no-alert post with pending evidence stays eligible for Echo-side
  reevaluation. Alerts may cite only evidence actually supplied.
- Dataset: JSON under `experiments/newsletter_v2/cases/<category>/`.
  Families use base + variants (`neg`, `boundary_neg`, `pos`,
  `boundary_pos`) with `text_overrides` / `caption_overrides` /
  `link_overrides` / `media_overrides`; variants never add or remove posts.
  Production-derived cases live under `cases/production/` with the owner's
  reviewed alert decisions preserved verbatim (`label_status:
  owner_approved`); never overwrite them from model outputs. Other cases
  remain `proposed_owner_review`; scoring proposed labels requires
  `--allow-proposed`. Link fixtures under
  `experiments/newsletter_v2/fixtures/` are shared deterministically across
  arms; never fetch fixture URLs, and keep syntheticness notes in fixture
  `source` metadata rather than model-facing inspection text (see the
  failure analysis for the measured interference).
- Notification policy: meaningful alerts, not speculative warnings; never
  alert solely for suspicious marketing, prize promotions or urgency,
  ordinary physical challenges, fictional or gaming violence, educational,
  preventive or journalistic content, or ambiguous slang/sarcasm; explicit
  promotion of adults-only (18+) channels is sufficient to alert. Do not
  overfit the prompt to individual Gold examples — the v0.2.1/v0.2.2
  iterations were rejected on evidence.
- Operational failures are classified (contract violation vs upstream)
  and never count as decisions; effective recall includes expected
  positives lost to operational failures, deferred and unresolved
  positives. Run outputs stay local and ignored under
  `experiments/newsletter_v2/results/`.

## Mandatory root-cause investigation before suppression (EDD)

**Never suppress unexplained data.** Before filtering, ignoring, dropping,
or classifying an unexpected input as contentless, investigate its
original payload and trace it across the entire processing pipeline.
Suppression must be evidence-based, never a workaround for an unsupported
format or an unexplained processing failure.

- Verify what the upstream provider actually emitted (event type,
  envelope, content fields, and relevant metadata), then compare each
  normalization, pseudonymization, persistence, enrichment, and analysis
  boundary. Distinguish genuinely content-free protocol traffic from
  content that was lost, unsupported, or not yet retrieved.
- Investigate representative examples and quantify affected and
  unaffected cases. Do not treat an `OTHER` type, null/empty text, a
  missing field, or a downstream error as proof that there is no relevant
  content. Check edits, replies, structured messages, media, and
  provider-specific formats wherever applicable, including other
  providers and chat types that share the mechanism.
- Document the root cause, evidence, scope, expected treatment, and any
  unresolved cases. If a format is unknown or a stage failed, distinguish
  that explicitly from a verified contentless event or successful
  no-alert outcome. Preserve existing durable retry/diagnostic paths;
  do not silently discard potentially relevant information.
- Fix information loss in the responsible layer and add regression
  coverage (and EDD evaluations when AI behavior is affected). Verify
  both that legitimate content reaches the consumer and that confirmed
  irrelevant protocol traffic does not produce duplicate analyses or
  spurious alerts. A decrease in error counts alone is not evidence of
  correctness.
- Investigate production read-only by default, using redacted metadata,
  authorized evidence, and synthetic fixtures. Never commit raw child
  messages, secrets, or personal data, or change production filtering,
  retention, replay, or deployment behavior without the required
  authorization. Existing evidence-backed suppression policies remain
  valid; re-open them if new evidence contradicts their assumptions.
