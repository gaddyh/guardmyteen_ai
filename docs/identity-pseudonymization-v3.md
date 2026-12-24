# V3 — identity-linked pseudonymization

V2 (fictional names) and its existing Gold artifacts remain frozen. V3 is
an additive standalone runtime and synthetic live experiment, not a
production change.

- P1/P2: stable participant labels within a child/chat/period. The connector
  adapter must resolve direction and authoritative sender identity first.
- Name references to a proven participant become the same P label, e.g.
  שלומי → P1, לשלומי → ל־P1. The model receives a local participant roster
  of P identifiers and known display names/aliases. It may also reference an
  explicit self-identification by a sender; guesses and ambiguous roster
  matches are rejected.
- Other people become E1/E2, keeping repeated aliases consistent. Names of
  the monitored child, contextual nicknames, ambiguous references and
  ordinary-word homonyms are preserved. Coverage gaps/ambiguities require
  review, not silent fallback.

The caller builds the period state using an authoritative local date, with
seven-day fixed buckets as the default. Example:

```python
from guardmyteen_ai.identity_pseudonymizer import (
    ChatIdentityRegistry, IdentityPseudonymizer, period_scope,
)

scope = period_scope(child_key, chat_key, local_message_date, period_days=7)
registry = ChatIdentityRegistry(key=secret_key, scope=scope, state=prior_snapshot)
# In the upstream adapter (not inside the model), allocate stable P IDs:
pid = registry.participant_id(normalized_sender_key)
# Build conversation with those P IDs and a roster such as {"P1": ["שלומי"]}.
detector = IdentityPseudonymizer(provider, model=detector_model)
result = await detector.pseudonymize(conversation, roster=roster, registry=registry)
# If ready, commit transformed messages and result.registry_state atomically.
# If review_required, explicitly resolve coverage/ambiguous mentions.
# If unresolved, no conversation/next state is returned; retry upstream.
```

Identity registry state contains HMACs, opaque scope hash and assigned IDs,
not original names or sender IDs. It remains pseudonymous, not anonymous.
The caller must persist and fence it atomically per chat/period. E identity
matching based on names/aliases is not authoritative: distinct people sharing
a name across separate blocks may still be conflated; detected collisions
in a block or conflicting existing alias mappings cause rejection. A
previous E may later become a P when a roster becomes available; automatic
historical relabeling is not implemented. Rotation breaks continuity between
periods by design. The current Echo P labels are request-local; these must
be replaced with period-stable IDs during a future integration.

The module does not accept a raw WAHA batch and never exposes phone numbers
or account IDs to the detector. It handles message text only. The original
conversation and display-name roster are still sensitive inputs: use an
approved local/privacy-boundary provider, and do not send live child
messages to an unapproved external service.

## Tests

```bash
python -m unittest discover -s tests -v
python -m experiments.evaluate_identity_detection --dry-run
python -m experiments.evaluate_identity_detection
```

Set PSEUDONYMIZATION_MODEL and OPENAI_API_KEY for the live synthetic test.
The original 99-case Gold generally lacks a verified P-to-name roster;
therefore it cannot by itself measure participant linking. Do not invent
this roster based only on arbitrary P1/P2 labels. First validate v3 on
synthetic roster-backed cases, then create independently reviewed
roster-backed Gold or approved WAHA-derived test blocks. Reuse the original
Cognitive decisions from the completed v2 comparison only after verifying
model, prompt hashes and exact original Gold input fingerprints. No
production ingestion, schema change, or real network calls from tests.

Hebrew prefix recovery: if the detector includes an attached preposition
in a name span (e.g. לשלומי), the transformer preserves that prefix only
when the shorter name שלומי is corroborated by the same linked entity or
a known roster alias. It inserts the connector ל־P1/ל־E1 rather than
dropping ל. A genuine initial letter, e.g. ליאור, is not stripped merely
because it resembles a preposition. If no corroborating shorter name is
available, the model span is used as returned; coverage of such cases
remains subject to the detector's accuracy.

## Immutable context (read-only previous messages)

`previous_messages` and `context` are read-only. The detector may use a
previous message as *evidence* (for example a sender self-identification
cited by `evidence_message_id`), but `apply_identity_plan` validates
transformation mentions against `latest_messages` exclusively. A plan
mention anchored to a previous message — the runtime root cause of
Echo's `immutable_context_violation` — is an invalid mention anchor and
is refused locally under the partial-pseudonymization policy: the mention
is dropped, its name stays verbatim in the committed window, no registry
change is staged, and the anchor is never silently relocated to another
message. The refusal is reported per reason
(`Mention anchored to immutable context`) and joins the bounded repair
loop like any other name refusal; the best application always wins and
previous messages keep their committed text byte-for-byte. The
replacement span map is keyed by latest message IDs only, so an accepted
mention cannot rewrite previous text even if a future code path let one
through. Echo's strict output-contract validation (previous messages and
context unchanged after pseudonymization) stays in place unchanged and
can no longer be tripped by a model plan; it still catches genuine
caller-side bugs.
