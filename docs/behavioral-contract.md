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
| suspicious_contact | Suspicious, manipulative or secretive contact from an apparent stranger | Innocuous contact from an unfamiliar person |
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
Positive evidence must include a latest message; negative evidence is empty.
Category must belong to the requested channel. Operational failures remain
separate errors.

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
