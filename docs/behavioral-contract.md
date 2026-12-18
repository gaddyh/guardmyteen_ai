# Behavioral Contract v0.1 (working draft)

One business decision: does what is happening warrant parental attention?
A true decision requires actionable evidence in the latest messages. Context
supports interpretation, not a new alert for an old event alone. A false
decision means no actionable evidence was found in the supplied window, not
a guarantee of safety. Operational errors are not false decisions.

## Product-side guardian exclusion (agreed policy)

Private conversations between the monitored child and a verified registered guardian of that child are excluded from analysis by product-side routing, not categorized as negative model results. Identity must be verified by product account/identity mapping, not guessed from names or message content. Other authority figures and unverified contacts remain eligible for analysis; ordinary school discipline or legitimate parental-like authority alone is not enough to warrant an alert. The exclusion is a deliberate coverage limitation: harmful exchanges within excluded guardian chats will not be detected by this analyzer. This policy is documented here for future product implementation; no routing code or API change is included.

## Channel scope and category boundaries (taxonomy v2)

Categories describe scenario families for dataset coverage, not model inputs, outputs, or alert thresholds. The seven agreed dataset categories are:

| Category | Private | Group | Newsletter | Positive boundary | Negative boundary |
| --- | --- | --- | --- | --- | --- |
| suspicious_contact | yes | yes | no | Unsolicited attempt by an apparent stranger to establish a personal connection, even if polite; suspicious contact | Innocuous contact, clarified wrong number or known-context legitimate contact |
| harassment_and_violence | yes | yes | no | Harassment, targeted humiliation, bullying, threats or interpersonal violence | Ordinary disagreement or reciprocal banter |
| social_exclusion | no | yes | no | Deliberate exclusion or coordinated ostracism | A missed invitation alone |
| exploitation_and_coercion | yes | yes | no | Manipulation, abuse of trust, grooming, coercion or extortion | Legitimate request, favor or ordinary negotiation |
| privacy_exposure | yes | yes | no | Suspicious requests for or dangerous sharing of personal information/media | Legitimate sharing |
| emotional_distress | yes | yes | no | Significant distress | Everyday frustration |
| harmful_content | yes | yes | yes | Age-inappropriate sexual or graphic violent content, gambling or drug promotion, encouragement of self-harm or dangerous behavior | Ordinary news, education or prevention |

Use the conversation and the child’s role, not keyword matching. Overlapping risks are natural; the model explains relevant behaviors in its reason without selecting a category. Unknown links alone do not prove harmfulness or safety. URL fetching and media processing are deferred.

Private uses up to five previous messages plus latest; group up to ten;
newsletter latest only. All channels share the same decision and evidence schema.

## Canonical input and output

Use short message IDs M1, M2, ... and stable participant IDs P1, P2, ...
within each analysis window for all other participants. The reserved sender
value `monitored_child` identifies messages from the monitored child. Include
monitored_child_name in the request metadata (not as a historical message).
The model-facing representation renders the reserved sender as
`<monitored_child_name> (monitored child)` in both context and latest, while
retaining other participant IDs, message IDs and metadata. This is intended to
help resolve name references and subsequent replies; its accuracy benefit
remains a hypothesis to test on approved cases, including same-name collisions.
Name matches in text alone are not sufficient evidence of identity. Keep context and latest messages chronological and disjoint.

One binary decision, concise reason, and evidence message IDs. No category, confidence, severity, or uncertainty field. Positive evidence must include a latest message. Negative decisions may cite evidence resolving an apparent concern, or leave evidence empty. Gold cases specify required and optional IDs; unrelated evidence fails evaluation. Operational failures remain separate errors.

## Canonical input envelope (implemented in repository, not deployed)

Separate chat-level metadata from the chronological message windows.
The product prepares this envelope; the AI service does not query WAHA.

```json
{
  "request_id": "example-1",
  "context": {
    "chat_type": "private",
    "chat_name": null,
    "is_saved_contact": false,
    "monitored_child_name": "Noa",
    "local_datetime": "2026-12-18T14:30:00"
  },
  "previous_messages": [
    {
      "id": "M1",
      "date": "2026-12-16",
      "time": "20:15",
      "sender": "P1",
      "text": "Hi"
    }
  ],
  "latest_messages": [
    {
      "id": "M2",
      "date": "2026-12-18",
      "time": "14:25",
      "sender": "monitored_child",
      "text": "Who is this?"
    }
  ]
}
```

- Chat type selects the analyzer. Chat name is optional, especially useful for
  groups and newsletters when already available. Do not call WAHA for it.
- Local date/time at analysis and per-message local date/time use the child's
  timezone. Upstream orders by actual chronological timestamp, including across
  midnight and multiple days; preserve that order in the model input.
- Private: up to five preceding messages plus latest; group: up to ten;
  newsletter: no preceding messages. Do not reset context at midnight or
  impose a context age limit for now. Test gaps of days, weeks and months.
- Previous messages and latest are disjoint. Only latest can trigger a new
  decision; previous messages support interpretation.
- Use observed child PushName when available, parent-configured name as fallback.
  Keep the reserved sender and model-facing name-plus-marker behavior.
- Do not send real chat identifiers, phone numbers or participant account IDs.
- Exclude first_seen_at and first_message_direction. Do not infer stranger
  status from an unseen sender or an absent contact name.
- Private only: optional `is_saved_contact`, supplied by the product from the
  batch-agent 0.5 enrichment. `true` means the resolved phone-number contact
  record has a nonblank synced address-book name; `false` means that record
  exists but has no saved name in the latest sync. Missing or null means unknown
  (including LID-only records, unresolved identities and unavailable stores).
  This is supporting context, not proof of familiarity, stranger status, intent,
  or safety. Never interpret missing as false. Use the most recent observed
  contact state available at analysis time, without additional WAHA API calls.
  Omit for groups and newsletters.
- Playground contact-state variants: the fixture's nonblank `chat_name` is
  a fictional saved-contact label or list of compatible labels. The runner
  expands each name only when `is_saved_contact` is true, and emits one null
  name for each false or unknown state in this controlled sweep. These two
  fields vary together, not as independent axes. Other real inputs may carry
  available chat metadata under the product contract. See AGENTS.md for the
  four dialogue variants per family and the name-variation methodology.
- Regression: compare identical private conversations with saved, unsaved and
  unknown contact state, including benign unsaved contacts, risky saved contacts,
  and recently saved contacts with potentially stale sync state.
- The request ID is internal metadata and is not sent to the model. Experiments supply it from the case ID.

## Future: background chat-context enrichment job

After a configurable number of completed analyses for a chat, an independent
background job may infer additional, reusable chat metadata. For example,
a group may be classified as family, official school group, friends, other,
or unknown. The number of analyses and the classification schema remain
to be decided. Use already available analysis observations and authorized,
minimal context; no extra WAHA calls.

The product-side background job owns scheduling and persistent per-chat
metadata. The AI service can expose a separate inference capability later.
Enrichment must not delay the safety analyzer, and a missing, stale or
uncertain inference must not prevent analysis. Treat inferred metadata as
context, never proof of safety, identity or intent. Reassess it when warranted,
as group purpose may change. Keep source/version and freshness available for
evaluation; validate that enrichment improves decisions before relying on it.
No worker, storage, classifier or enrichment API is being implemented now.

## Pending name-reference regression cases

Use the following illustrative alias mismatch: the configured monitored-child
name is "מיקוש ילדה אהובה שלי", while conversation text refers to the child as
"מיקה" and/or "mika". These are planned synthetic test cases, not approved Gold.

- Hebrew reference: earlier messages mention "מיקה", then the monitored child responds.
- Latin-script reference: earlier messages mention "mika", then the monitored child responds.
- Mixed-script reference: both spellings occur in one window.
- Negative control: another participant with the same name is the actual target;
  the monitored child is not implicated merely by the name match.
- Compare the parent-configured label against the child's observed WhatsApp
  PushName, including cases where the PushName is unavailable or itself a nickname.
- Evaluate reference resolution and attribution separately; sender identity
  remains deterministic from the monitored account's outbound messages.

No additional WAHA API calls are required for this planned approach.
The product supplies the observed child PushName when available, with the
parent-configured name as fallback; the AI service does not call WAHA.

## Initial dataset plan

14 channel/category combinations: 6 private, 7 group, 1 newsletter.
Build human-reviewed scenario families using the four dialogue variants in
AGENTS.md when realistic; prioritize real production cases and approved
labels. Coverage targets are planning estimates, not a completed dataset. Track scenario families by dataset directory; category is not an expected-output field.
Use only fictional names and synthetic/de-identified messages in Git.
Separate held-out data by scenario family; never tune on held-out cases.
Run full regression before changing a prompt, with independent held-out
checks; use the same analysis engine in production and evaluations.

Later: independent judges, representative blind review, and PPI. No product
queue or persistent judge worker in this service yet.
