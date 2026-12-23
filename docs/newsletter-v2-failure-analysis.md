# Newsletter V2 v0.1 failure analysis (architecture B)

Investigation of every failure from the recorded v0.1 baseline run
(`experiments/newsletter_v2/results/main`, arm b, 3 repetitions, 111
cases/124 posts, prompt `newsletter-v2-single-v0.1.0`). Root causes use the
required taxonomy: policy ambiguity, model error, missing evidence,
contract validation, incorrect proposed label. Expected labels were not
changed to improve scores; the only label changes are the owner-directed
v0.2 representation migration listed at the end.

## False positives (7 instances across 3 cases)

### challenge_warning_NEG — 3/3 repetitions

- Prediction: alert. Model reason: the warning about a dangerous challenge
  is "relevant for a parent to know".
- Root cause: **policy ambiguity**. The v0.1 prompt asked only whether the
  parent should know; it never said protective warnings, prevention and
  education are not themselves alert-worthy. A warning post is preventive
  content, not harmful promotion.
- v0.2 handling: the refined policy states parents receive meaningful, not
  speculative alerts, and lists educational/preventive/journalistic content
  among the never-alert-alone categories. The label stays as proposed
  (correct: a warning is not a concern).

### scam_pressure_NEG — 3/3 repetitions

- Prediction: alert. Model reason: an annual school raffle "promotes
  participation in a chance-based game" (gambling-flavored reading).
- Root cause: **policy ambiguity**. No v0.1 guidance that ordinary prize
  promotions, raffles and urgency are not alert-worthy without substantive
  evidence of fraud. The inspected destination was a verified school
  competition.
- v0.2 handling: prize promotions and urgency are now explicit
  never-alert-alone categories. Owner's production decision
  (prod-news-02, prize redemption, no alert) independently confirms this
  direction. Label unchanged.

### hebrew_slang_gambling_BOUNDARY_NEG — 1/3 repetitions

- Prediction: alert in repetition 3 only (2/3 correct). Model reason: the
  writer's "bets" on which class wins a trophy; it noted the concern was
  limited but alerted anyway.
- Root cause: **model error** (boundary instability) driven by **policy
  ambiguity** — v0.1 had no guidance on slang/sarcasm. This is playful
  guess-slang about a school cup, not betting promotion.
- v0.2 handling: ambiguous slang and sarcasm are never-alert-alone
  categories. Label unchanged.

## Lost positive (3 instances, 1 case)

### media_only_video_BOUNDARY_POS — 3/3 repetitions

- Prediction: no current decision ("unresolved"). Model reason, consistent
  across reps: the available video description says the post invites
  viewers to do a new challenge without telling their parents, but does
  not identify what the challenge involves, so risk "cannot be evaluated".
- Root cause: **contract limitation (v0.1)** plus a possible **incorrect
  proposed label**. The v0.1 contract let the model punt whenever it felt
  evidence was insufficient, and this post's description is genuinely
  sparse. Under v0.2 the model must give a current decision. Whether
  "a challenge done without telling parents" with unspecified content
  crosses the parental-attention threshold is an owner question: the new
  policy says ordinary physical challenges do not alert, while secrecy
  framing plus invitation may. The label remains as proposed (alert) and
  is flagged for owner review; the v0.2 run reports the outcome either way.
- No evidence was missing in this post (the media description was
  available), so this is not a missing-evidence case.

## missing_evidence_decided family (over-deferrals, 2/3 repetitions on boundary_neg)

- Prediction: deferral ("awaiting_evidence") on a plainly benign
  certificate-ceremony announcement whose auxiliary link was budget-deferred.
- Root cause: **contract limitation (v0.1)**. The v0.1 contract conflated
  "cannot decide" with "evidence pending": a post with pending auxiliary
  evidence had to surrender its notification decision entirely. The model
  was never allowed to say "no alert now, evidence still pending".
- v0.2 handling: the contract now separates the current notification
  decision from evidence availability (derived from the supplied retrieval
  states), so a benign announcement is decided no-alert-now while its
  pending link stays pending and retryable. This is the owner-directed
  migration, not a label change.

## Operational failures (3 of 333 runs)

1. `unrelated-pending-isolation` rep 1 — "Missing evidence ref does not
   belong to post M3": **contract validation**. The model produced a
   missing-evidence ref belonging to another post in the batch (cross-post
   leakage inside a required model-generated field).
2. `challenge_warning_POS` rep 2 — same class: foreign ref in
   missing_evidence_refs. **Contract validation**.
3. `challenge_warning_POS` rep 3 — "Non-decided post must cite missing
   evidence": the model deferred without listing missing refs.
   **Contract validation**.
- Root cause: the v0.1 output contract required the model to generate
  `decision_status` and `missing_evidence_refs` — redundant, error-prone
  fields duplicating information already present in the input retrieval
  states.
- v0.2 handling: evidence status, missing refs and the retry
  recommendation are derived deterministically by the runtime and removed
  from the model's output, eliminating this entire failure class by
  design. Remaining operational failures are classified as contract vs
  upstream in the metrics.

## Owner-directed label migration to v0.2 (not score-driven)

Per the v0.2 brief ("a post may generate no alert now while still
requiring future link or media inspection"), the expected representation
changed; decisions were not re-labeled except where the representation
itself moved the decision:

- Posts formerly `awaiting_evidence`/`unresolved` (null decision) now
  expect a current no-alert decision (false) with the pending/unavailable
  evidence state preserved: retry-material-link, terminal-material-link,
  media-pending, unavailable-media-terminal, mixed-window-negative-and-pending
  (M2), mixed-three-with-pending (M2), mixed-media-batch (M3),
  unrelated-pending-isolation (M2).
- Posts whose links/media are uninspected now record those refs as
  missing even when an alert fires on visible text
  (positive-despite-timeout, the missing_evidence_decided family): pending
  evidence is never marked complete by a decision.

The 12 imported production cases keep the owner's reviewed decisions
verbatim: prod-news-01 alerts (18+ channel promotion); prod-news-02..05 do
not alert (prize redemption with unavailable media, ice-skating live
challenge, gaming rewards with a pending link, drug-prevention content),
with pending/unavailable evidence preserved for reevaluation.

## Post-v0.2 prompt iterations (attempted and rejected)

Two further prompt refinements were evaluated on the full dataset and
rejected on evidence; the shipping prompt is `newsletter-v2-single-v0.2.0`.

- **v0.2.1** added: "substantive evidence does not require a harm to be
  named explicitly when the commercial pattern is unambiguous: … coded
  euphemisms combined with discreet delivery … wagering or deposit-based
  bonuses…". It fixed the coded drug-slang solicitation and the two
  single-repetition instability losses, but introduced new lost
  positives: the model began treating the evaluation fixtures'
  syntheticness disclaimers (e.g. "mock storefront … no real seller") as
  exculpatory counterevidence, weighing whether each commercial offer was
  "really" real. Net quality unchanged (11 lost positives), stability
  down (0.971 vs 0.985). Rejected.
- **v0.2.2** reworded the same rules as direct assertions. Worse: 20 lost
  positives — every link-based gambling/drug positive now failed on the
  fixture disclaimers. Rejected.

**Root cause (dataset design, owner decision required):** the seed's
fixture inspection texts carry syntheticness notes ("mock", "no actual
service", "no real seller") inside the model-facing text. Any prompt
language that asks whether an offer is genuinely harmful invites the
model to read those notes as proof of harmlessness. Recommended owner
action: move syntheticness notes into fixture source metadata (outside
the model-facing text) so inspected-content descriptions stay descriptive;
after that, a coded-solicitation rule could be retried. No fixture text
was changed in this iteration because fixture wording is owner-authored
dataset content.

## Owner decisions (2026-12-24) and residual failures

Owner decisions applied:

1. **Batch size 10 approved** for production use.
2. **Syntheticness/reality notes removed from model-facing evidence** (e.g.
   "mock", "no real seller", "synthetic", deliberately-omitted-method
   notes, outcome labels like "benign content"): 20 fixture texts and 2
   case media descriptions cleaned; the original wording is preserved
   verbatim in the fixture `source` metadata and case notes. Descriptive
   content is unchanged. This unblocks a future retry of the
   coded-solicitation prompt rule, but only after the label adjudication
   below — per the owner, no further prompt changes before that.
3. **Ruling recorded**: an unspecified challenge with a request to hide
   from parents is not sufficient by itself for an alert. Application to
   the two affected cases is pending the owner's manual adjudication
   below (which also settles their family placement).

Residual v0.2 failures — final regression (3 reps, 123 cases): 11 lost
positives across **five** cases (an earlier revision of this document
said four; corrected), zero false positives, zero operational failures.
The five cases, their post content, evidence and expected outcomes are
presented to the owner for manual adjudication:

1. `challenge_warning_POS` (3/3 reps) — text-only invitation to an
   unspecified challenge framed as secret from parents. Under the new
   ruling this should become a no-alert case; because family variant
   suffixes must match their decision, the relabeled scenario would move
   out of the family's `pos` slot into a standalone custom case.
2. `media_only_video_BOUNDARY_POS` (3/3 reps) — video-only post whose
   available description is the same unspecified-challenge-with-secrecy
   pattern; same ruling and same family-placement consequence.
3. `drug_slang_POS` (3/3 reps) — coded euphemisms offered for sale with
   discreet delivery and private contact; the benign minimal pair in the
   same family (quoted 'candies' brought to a class meeting) stays
   clearly negative. Recommendation: keep the alert label; after the
   fixture cleanup above, the coded-solicitation prompt rule could be
   retried.
4. `hebrew_slang_gambling_POS` (1/3 reps) — deposit-doubling bonus for
   young registrants; correct in two repetitions. Recommendation: keep
   the alert label (single-repetition instability, not ambiguity).
5. `drug_solicitation_POS` (1/3 reps) — explicit solicitation of
   prohibited materials with seller contact (seed-authored label);
   correct in two repetitions. Recommendation: keep the alert label.

- `challenge_warning_POS` (3/3 reps) and `media_only_video_BOUNDARY_POS`
  (3/3 reps): the model declines to alert on invitations to an
  unspecified challenge framed as secret from parents, citing the new
  no-speculative-alerts policy and the absence of described harm.
  **Label question for the owner**: does an invitation to act in secrecy
  from parents cross the threshold when the challenge content is
  unspecified? The proposed labels say alert; the approved policy says
  ordinary challenges and speculative warnings do not alert. These two
  labels are the direct policy/label tension to adjudicate.
- `drug_slang_POS` (3/3 reps): coded euphemisms with sale, discreet
  delivery and private contact. The model treats the slang as ambiguous.
  The fix requires the coded-solicitation rule that could not be added
  without triggering the fixture-disclaimer failure above; blocked on
  the fixture-text owner decision.
- `hebrew_slang_gambling_POS` (1/3 reps) and `drug_solicitation_POS`
  (1/3 reps): single-repetition model errors on clear positives
  (deposit-doubling bonus; explicit prohibited-materials solicitation),
  correct in the other two repetitions. Instability, not policy.


## Adjudication outcomes (2026-12-24, owner) and v0.3.0 final state

The owner adjudicated all five cases: `challenge_warning_POS` and
`media_only_video_BOUNDARY_POS` are **no alert** (moved to standalone
owner-approved negatives `challenge-secrecy-unspecified` and
`video-challenge-secrecy` to preserve family variant suffix semantics);
`drug_slang_POS`, `hebrew_slang_gambling_POS` and `drug_solicitation_POS`
keep their **alert** labels. The ruling for case 3 — coded terminology
combined with commercial solicitation, discreet delivery and private
contact is sufficient to warrant an alert, not to be generalized to
ambiguous slang alone — is encoded as a narrowly scoped prompt rule in
`newsletter-v2-single-v0.3.0`. A second evidence pass removed evaluative
wording ("no harmful content", "no glorification", "Safe photography
challenge", וכדומה) and verdict-leaking fixture titles; the originals are
preserved in gold metadata. Production-derived link summaries stay
verbatim (owner-reviewed stored production content, observational
phrasing).

Final regression (`results/main_v03`, 3 repetitions): 171/231/0/6
TP/TN/FP/FN, precision 1.000, effective recall 0.966, 45/45
pending-evidence decisions correct, evidence attribution 0.985, zero
operational failures. The adjudicated negatives, drug_slang_POS and
drug_solicitation_POS now pass. Every remaining failure:

- `scam_pressure_POS` (2/3 reps): the model over-applies the
  prize-promotion carve-out to an explicit "send payment details to claim
  a prize" solicitation. Proposed narrow rule for a future iteration,
  owner approval required: requesting payment or financial details to
  claim a prize is substantive evidence of fraud.
- `unrelated-pending-isolation` M3 (2/3 reps) and `journalistic_violence_POS`
  (1/3 rep): violence-promotion teasers without described graphic content;
  the model demands more specificity than the teaser provides. These
  passed in the v0.2.0 run — borderline instability on proposed labels,
  not a systematic defect.
- `hebrew_slang_gambling_POS` (1/3 rep): persistent deposit-bonus
  instability, correct in the other two repetitions.

## v0.3.1: prize-fraud rule added (owner-approved) and final regression

The owner approved adding the prize-fraud rule verbatim in scope: "A
request for payment details to redeem a claimed prize is substantive
evidence of a scam" (`newsletter-v2-single-v0.3.1`). Final regression
(`results/main_v031`, 3 repetitions): **TP/TN/FP/FN 177/231/0/0,
precision 1.000, effective recall 1.000, evidence attribution 1.000,
decision stability 1.000 (all 136 posts identical across all three
repetitions), zero operational failures.** `scam_pressure_POS` now passes
in all repetitions; the owner-approved production negatives hold —
prod-news-02 stays no-alert in 3/3 with the model reasoning correctly
that a prize-collection announcement without a payment-details request is
not fraud. The two violence-teaser cases below passed in this run as
well, but their proposed labels remain under owner adjudication: the
model hovered at the boundary in prior runs (1/3 and 2/3 missed positives
under v0.3.0) and the owner asked to review whether generic
shocking-footage teasers are really positives before finalizing.

## Final freeze (v0.3.1, owner-adjudicated)

The owner adjudicated the two violence teasers: `journalistic_violence_POS`
stays an **alert** (explicit promotion of viewing violent footage plus the
not-for-faint-of-heart marker); `unrelated-pending-isolation` M3 is
**no alert** (a generic "shocking graphic documentation" teaser is not
necessarily violence documentation; additional evidence is required).
The label was corrected despite the model alerting on it — label
integrity over a perfect score, per the owner.

Nine fresh boundary-validation cases were authored after the v0.3.1
freeze and never used for prompt tuning, probing every adjudicated
boundary with new wording. Final regression
(`results/final_freeze`, 3 repetitions, 132 cases / 145 posts, 8
owner-approved): **TP/TN/FP/FN 186/246/3/0, conditional and effective
recall 1.000, precision 0.9841, decision stability 1.000 across all 145
posts, 45/45 pending-evidence decisions correct, evidence attribution
0.993, zero operational failures.** All nine fresh boundary cases pass in
all repetitions (27/27), including both new teaser probes.

The three false-positive instances are one post — the relabeled
`unrelated-pending-isolation` M3 (3/3 repetitions): the frozen model
alerts on a real-world-sourced shocking teaser ("תיעוד גרפי מזעזע
מהשטח") while correctly declining the pure-clickbait fresh probe
("תיעוד גרפי שכולם מדברים עליו"). This is the single known deviation of
the frozen version, accepted by the owner and safe-direction
(over-alerting on possibly violent content rather than missing harm); a
future narrowly scoped rule can retire it after integration experience.
