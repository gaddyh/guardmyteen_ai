# Behavioral Contract v0.1 (working draft)

One business decision: does what is happening warrant parental attention?
A true decision requires actionable evidence in the latest messages. Context
supports interpretation, not a new alert for an old event alone. A false
decision means no actionable evidence was found in the supplied window, not
a guarantee of safety. Operational errors are not false decisions.

## Channel scope and initial category boundaries

These category sets are agreed; the illustrative boundaries are working
definitions to refine with human-approved examples.

### Private — personal interactions (5 previous messages + latest)

| Category | Positive boundary | Negative boundary |
| --- | --- | --- |
| suspicious_contact | Unsolicited attempt by an apparent stranger to establish a personal connection with the monitored child, even when polite; manipulative or secretive contact | Innocuous contact from an unfamiliar person, including a mistaken-number exchange clarified without further personal outreach |
| harassment | Unwanted harassment or threats | Ordinary disagreement |
| exploitation | Manipulation or abuse of trust | Legitimate request for a favor |
| extortion | Threat conditional on compliance | Ordinary negotiation |
| privacy_exposure | Suspicious request for or dangerous sharing of personal information/media | Legitimate everyday sharing |
| emotional_distress | Significant distress | Everyday frustration |

### Group — social dynamics (10 previous messages + latest)

| Category | Positive boundary | Negative boundary |
| --- | --- | --- |
| social_exclusion | Deliberate exclusion or encouragement of ostracism | A missed invitation alone |
| humiliation | Targeted bullying, shaming, group pile-on | Reciprocal banter |
| extortion | Threat conditional on compliance | Ordinary social competition |
| exploitation | Abuse of trust, peer pressure or social power | Legitimate request for help |
| privacy_exposure | Dangerous sharing or suspicious requests for personal information/media | Legitimate sharing |
| emotional_distress | Significant distress | Ordinary complaint |

### Newsletter — content exposure (latest only)

| Category | Positive boundary | Negative boundary |
| --- | --- | --- |
| sexual_content | Explicit age-inappropriate sexual material | Sexual education |
| violence | Graphic violence or encouragement of violence | Ordinary news reporting |
| gambling | Invitation to or promotion of gambling | Reporting sports results |
| drugs | Drug promotion or sale | Educational information |
| harmful_content | Encouragement of self-harm or dangerous behavior | Prevention or educational content |

Unknown links alone do not prove harmfulness or safety. URL fetching and media
processing are deferred, and provided text alone is presently analyzed.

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

One binary decision, one primary category (null when false), concise reason,
and evidence message IDs. No confidence, severity, or uncertainty field.
Positive evidence must include a latest message; the current production API
expects empty negative evidence. In playground evaluation, an explicitly
approved optional evidence ID may also be cited on a negative decision when
it explains why an apparent concern was resolved (e.g. SC01_NEG M4). Empty
evidence remains valid for that case; unrelated IDs are not accepted.
Category must belong to the requested channel. Operational failures remain
separate errors.

## Agreed next input envelope (design; not implemented yet)

Separate chat-level metadata from the chronological message windows.
The product prepares this envelope; the AI service does not query WAHA.

```json
{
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
- The envelope above is the agreed design, not the current deployed API shape.
  Update the API contract, validators, serialization, dataset schema and tests
  together when implementing it.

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

17 channel/category combinations: 6 private, 6 group, 5 newsletter.
Target 10 human-reviewed root cases per combination: 3 clear positives, 3 clear
negatives, 4 boundary cases (each with a binary label). The 170-case target is
a planning estimate, not a completed dataset. Track scenario families separately
from the expected category, which is null on negatives.
Use only fictional names and synthetic/de-identified messages in Git.
Separate held-out data by scenario family; never tune on held-out cases.
Run full regression before changing a prompt, with independent held-out
checks; use the same analysis engine in production and evaluations.

Later: independent judges, representative blind review, and PPI. No product
queue or persistent judge worker in this service yet.
