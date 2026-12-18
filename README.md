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

Python 3.13 recommended. Install and run locally:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
# Edit .env: set a supported structured-output OpenAI model and both secrets.
set -a; source .env; set +a
uvicorn guardmyteen_ai.api:app --host 127.0.0.1 --port 8000
```

Only use synthetic or appropriately de-identified, approved data for development. Keep the production service private
behind TLS and network access controls; bearer authentication is required for
analysis. The health endpoint only indicates process liveness.

## API

POST /v1/analyze — supply your bearer token and a chronological message window.
Use short message IDs (M1, M2) and participant IDs (P1, P2). Supply the monitored child name as request context metadata. The reserved sender value `monitored_child` identifies the monitored child; every other sender uses a participant ID. Do not send account or parent IDs. Use fictional names in repository datasets.

```json
{
  "request_id": "example-1",
  "context": {
    "chat_type": "private",
    "chat_name": null,
    "is_saved_contact": null,
    "monitored_child_name": "Noa",
    "local_datetime": "2026-12-18T12:00:00"
  },
  "previous_messages": [],
  "latest_messages": [
    {"id": "M1", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "See you tomorrow!"}
  ]
}
```

- The AI engine renders the reserved sender as `Noa (monitored child)` for the model in both context and latest. Other participant IDs remain unchanged. The name helps interpret references; matching text alone is not proof of identity.
- Private: up to 5 context messages plus latest.
- Group: up to 10 context messages plus latest.
- Newsletter: no context; assess text and links provided in latest. No URL fetching.
- A provisional maximum of 50 latest messages per request; upstream owns splitting.
- Result: binary `parent_should_know`, reason, evidence IDs and model/version/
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
pip install rich
python experiments/run.py
# Or pass a case file or directory.
```

The API and experiment runner share AnalysisEngine, provider, validators and channel prompts. The runner reports TP/TN/FP/FN, evidence matches and operational errors, grouped by dataset category. Category is not model input or output. It returns nonzero for decision/evidence discrepancies or operational errors. Offline tests require no model credentials. Cases are JSON under `experiments/cases/`; see AGENTS.md for the scenario family and variant format.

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


## Offline prompt optimization (DSPy GEPA)

DSPy is an optional development dependency, never used by the API or worker.
GEPA mutates only the selected channel's prompt; student rollouts call the
existing AnalysisEngine and OpenAI Responses provider, with the exact
model-facing JSON and decision schema. There are no few-shot demonstrations.
The separate reflection LM receives the synthetic/de-identified training
conversations, decisions and evaluation feedback; only use approved inputs.
Caching and DSPy LM history are disabled, and provider storage is disabled
for student and reflection requests (not a zero-retention guarantee).

```bash
pip install -e '.[optimization]'
set -a; source .env; set +a
python -m experiments.optimization.run_gepa --channel private --dry-run
python -m experiments.optimization.run_gepa --channel private --budget 150
```

Run per channel (`private` or `group`); if there are insufficient distinct
families, the experiment refuses to split rather than leaking siblings.
The deterministic split keeps contact/context variants, legacy SC01
siblings, and ET01 mirrors together. Validation is used for selection,
not an independent test. Optional `--reflection-model` (or
`OPENAI_REFLECTION_MODEL`) defaults to the same configured model.
The GEPA budget is approximate, excluding reflection and the two full
selected-channel Gold passes. For 56 private examples, a budget of 150
means roughly 262 student calls plus reflection.

The search metric is binary decision correctness. Evidence feedback is
recorded separately. After the search, baseline and candidate are run on
every selected-channel Gold variant, producing confusion counts and
per-case decision/evidence comparisons. The candidate is rejected for
operational errors, new FNs, increased FN/FP counts, reduced evidence-pass
count, or lack of FP improvement on Gold. Correlated variants are not
independent production samples.

Artifacts (`baseline.txt`, `candidate.txt`, `report.json`) are written to
an ignored local directory; use `--output experiments/optimization/runs/second`
for a new run. Candidate instructions can contain conversation excerpts:
review them, and do not commit raw optimization artifacts.

For a separate approved, de-identified held-out set, pass
`--heldout /path/to/heldout`. It is evaluated only after selection.
Identical inputs and overlapping family IDs are rejected; the owner must
also verify that different IDs do not encode the same underlying events.
Without a held-out set, the candidate remains provisional. A passing
report is not deployment approval. No prompt is installed automatically.
Before installing any candidate, run the full Gold regression, including
the unchanged channels, and obtain an independent held-out result and
human approval. For manual candidate replay:

```bash
python experiments/run.py experiments/cases/private \
  --prompt experiments/optimization/runs/candidate/candidate.txt
python experiments/run.py experiments/cases/group
```
