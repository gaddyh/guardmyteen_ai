# WAHA identity batch replay (experimental)

The experiment mirrors the wire contract in Echo's commit
`10774648abdd23fff293c170cb98dd90502e36267f`:
`src/echo_v2/app/waha_routes.py::_parse_batch/_parse_message`, text extraction in
`src/echo_v2/services/waha_messages.py::parse_envelope`, and analyzer-facing
sender labels/child flag in `src/echo_v2/services/guard_conversation_payload.py`.
The private fixture is built from selected production `waha_event_inbox` rows:
38 scrubbed text messages in 31 projected real batch groups across three
group chats/two monitored accounts, plus eight synthetic stress messages in
six batches. Real identifiers, push names, and timestamps are replaced;
unverified name references were removed, and unused GOWS fields and media are
omitted. This is not a full original raw payload export or an exact global
arrival schedule.

```bash
python -m experiments.replay_waha_identity_batches
python -m experiments.replay_waha_identity_batches --live
```

The first invocation uses independently prepared reference plans; the second
uses the configured live model on the scrubbed fixtures. Neither touches
production or stores a real WhatsApp identifier. The harness restarts its
SQLite connection between batches, tests resends under the same and different
batch IDs, an injected rollback, same-session chat isolation, an eight-day
gap, a late message, and the downstream analyzer sender/child flag.
It uses up to 10 already-transformed same-day messages as immutable context.
The registry scope is stable child/chat, not day/period-based.

Not production integration: Echo currently durably writes the **raw GOWS data**
into waha_event_inbox before its consumer parses it. If the goal is no raw
third-party names in the Echo database, the transform must happen upstream
of that write, or the inbox contract/placement must be changed. The test
uses a single-writer SQLite transaction and plaintext **synthetic** roster
aliases; production needs protected roster state or trusted upstream roster,
a per-chat lock/CAS and atomic message/registry commit. Echo's existing
resolve_sender_labels must consume persisted P IDs rather than generate new
labels from each analysis window. Real revisions, media, missing/alternate
JID resolution, E-to-P promotion, concurrent workers and retention boundaries
are not solved by this harness. Revision conflicts are held, not overwritten.
