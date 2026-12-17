# Golden dataset

Human-approved, version-controlled cases only. Use fictional child names,
synthetic or de-identified messages and short M1/P1 identifiers. Use the reserved sender value `monitored_child` for
messages written by the monitored child; no separate boolean.
JSONL: {"case_id":"...", "request":{...}, "expected":{"parent_should_know":false,"category":null}}.
Positive cases require a category valid for the channel. Track scenario family
and intended scenario category separately from the expected decision.
See the [behavioral contract](../../docs/behavioral-contract.md) for the
proposed 170 root cases. Do not commit identifiable child conversations.
No baseline is claimed yet.
