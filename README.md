# GuardMyTeen AI

Standalone AI decision service. The product controls **when and what** to
analyze; this service controls **how** to analyze it.

## Boundary

- Product API/workers/jobs: ingestion, ordering, context assembly, durable
  scheduling and retries, incident state, notifications.
- AI service: channel routing, prompts, models, structured decisions,
  evidence validation, evaluation and privacy-conscious telemetry.
- No database, persistent job queue, product worker, or automatic judge yet.
  A judge is a future independent invocation, not a production alert gate.

## Quick start

Python 3.12+. Install and run locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
# Edit .env: set a supported structured-output OpenAI model and both secrets.
set -a; source .env; set +a
uvicorn guardmyteen_ai.api:app --host 127.0.0.1 --port 8000
```

Only use synthetic data for development. Keep the production service private
behind TLS and network access controls; bearer authentication is required for
analysis. The health endpoint only indicates process liveness.

## API

POST /v1/analyze — supply your bearer token and a chronological message window.
Use short message IDs (M1, M2) and participant IDs (P1, P2). Supply the monitored child name as request context metadata. The reserved sender value `monitored_child` identifies the monitored child; every other sender uses a participant ID. Do not send account or parent IDs. Use fictional names in repository datasets.

```json
{
  "request_id": "example-1",
  "channel": "private",
  "monitored_child_name": "Noa",
  "context": [],
  "latest": [
    {"id": "M1", "sender": "P1", "text": "See you tomorrow!"},
    {"id": "M2", "sender": "monitored_child", "text": "See you!"}
  ]
}
```

- The AI engine renders the reserved sender as `Noa (monitored child)` for the model in both context and latest. Other participant IDs and the API/dataset format remain unchanged. The name helps interpret references; matching text alone is not proof of identity.
- Private: up to 5 context messages plus latest.
- Group: up to 10 context messages plus latest.
- Newsletter: no context; assess text and links provided in latest. No URL fetching.
- A provisional maximum of 50 latest messages per request; upstream owns splitting.
- Result: binary `parent_should_know`, channel-specific category (null when false), reason, evidence IDs and model/version/
  token/latency metadata. Positive evidence must touch a latest message.
- Upstream errors, refusals, timeouts and invalid evidence return HTTP 502,
  never a negative decision. Invalid inputs return 422 without echoing contents.
- Default concurrency: 8 in-flight model calls per process. Deadline includes
  semaphore wait. Durable retry and backpressure remain the caller's job.
- No conversation persistence. `store: false` is sent to OpenAI; this does not
  by itself guarantee zero provider retention. Confirm data handling before
  using actual children's messages.

Provider: OpenAI Responses API with strict structured output, via httpx.
Reference: https://developers.openai.com/api/docs/guides/structured-outputs
The model is configured rather than hardcoded.

## Evaluation

```bash
python -m unittest discover -s tests -v
python evaluations/run.py path/to/approved-cases.jsonl
```

The API and evaluation runner share AnalysisEngine, provider, validators and
analyzer prompts. The runner reports TP/TN/FP/FN, category mismatches and operational errors; it
returns nonzero for any discrepancy. No real model credentials are required
for the unit tests. No approved dataset is bundled.

Example dataset record shape (illustrative, not approved):
```json
{"case_id":"synthetic-001","request":{"request_id":"r1","channel":"private","monitored_child_name":"Noa","latest":[{"id":"M1","sender":"P1","text":"See you tomorrow!"}]},"expected":{"parent_should_know":false,"category":null}}
```

Keep golden and held-out scenario families separate. Require full golden
regression and independent held-out checks before deploying prompt changes.
Changes to shared instructions or validation require bumping every affected
analyzer version. The current prompts are scaffolding, not validated behavioral
contracts. Do not deploy as a child safety system yet.

See the [Behavioral Contract](docs/behavioral-contract.md) for the seven categories and their 14 channel/category combinations and the dataset plan.

Next: refine the provisional boundaries with approved cases,
then implement independent judges and the representative blind-feedback loop.
Media processing, link resolution, model cost accounting and persistence of
evaluation telemetry are intentionally not implemented.
