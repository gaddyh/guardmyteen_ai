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

### Newsletter V2 (standalone, not in the production API)

A separate analyzer runtime and evaluation infrastructure for independent
newsletter posts with Echo-supplied link inspection and media analysis
results (no URL fetching). Architecture B (single model, per-post
decisions) is approved; the current notification decision is separated
from derived evidence availability so pending evidence is never marked
complete by a no-alert decision. The dataset holds 123 cases including 12
production-derived cases with owner-reviewed alert decisions preserved
verbatim. See [docs/newsletter-v2.md](docs/newsletter-v2.md) and
[docs/newsletter-v2-failure-analysis.md](docs/newsletter-v2-failure-analysis.md).

```bash
python -m experiments.newsletter_v2.run_eval --dry-run
python -m experiments.newsletter_v2.run_eval --allow-proposed --repetitions 3
python -m experiments.newsletter_v2.run_batch_experiment --allow-proposed --repetitions 3
```

Next: refine the provisional boundaries with approved cases,
then implement independent judges and the representative blind-feedback loop.
Media processing, link resolution, model cost accounting and persistence of
evaluation telemetry are intentionally not implemented.


## Offline private prompt A/B (no DSPy or GEPA)

Compare the production prompt against a single first-sentence change from
"risks" to "concerns about ... safety or wellbeing". All other instructions,
the model, exact request envelope, provider and schema remain identical.

```bash
python -m experiments.optimization.run_ab --dry-run
python -m experiments.optimization.run_ab --repeats 1
# Independent repeated comparison (separate output directory):
python -m experiments.optimization.run_ab --repeats 3 \
  --output experiments/optimization/runs/wellbeing_ab_3
```

On current private Gold this uses 112 calls for one repeat or 336 for three.
It reports each arm's confusion counts, per-round counts, per-family accuracy
and equal-family macro accuracy, and saves both prompts and detailed JSON.
An operational error remains separate from TN. All runs are exploratory;
no candidate is deployed or uses held-out data. Outputs are local/ignored.

### Ambiguity experiment (binary)

Compare the unchanged production baseline with the same prompt plus one sentence:

> When the meaning of a message is ambiguous, consider plausible benign and concerning interpretations before assessing the risk.

```bash
python -m experiments.optimization.run_ab --experiment ambiguity --repeats 1
```

This isolates interpretation ambiguity (e.g. Hebrew כדורים can mean balls or pills)
without changing output labels, context, examples or deployment. The terminal
also shows both arms' reasons for mistakes and HC01 boundary variants; the local
report includes every reason and evidence IDs. Default output: `runs/ambiguity_ab`
under `experiments/optimization`. Use a new `--output` directory for reruns.

### Group relevance experiment (A/R)

Compare the exact group baseline A against R, which appends just one sentence:

> Consider what the situation means specifically for the monitored child.

```bash
python -m experiments.optimization.run_ab --experiment relevance --dry-run
python -m experiments.optimization.run_ab --experiment relevance --repeats 1
```

Only group Gold is loaded (43 expanded cases at introduction; 86 model calls
for one repeat). Compare total and per-involvement decision counts, both arms'
reasons for mistakes, and new false negatives. Involvement remains evaluation
metadata, never model input. No change to severity threshold, production prompts,
Gold, or held-out. Artifacts default to `experiments/optimization/runs/relevance_ab`;
use a new `--output` directory for repeat runs.

### Group cognitive questions (A/R/Q)

```bash
python -m experiments.optimization.run_abc --experiment cognitive --dry-run
python -m experiments.optimization.run_abc --experiment cognitive --repeats 1
```

A and R are identical to the group relevance experiment. Q reorganizes the
prompt around three questions: what is happening, how concerning the situation
is, and what it means for the monitored child. It replaces the standalone
distinction instruction, retains the same final decision question and uses
the same binary output schema. No extra reasoning fields or decision rules.
One repeat on 43 group Gold variants uses 129 calls. Report paired new FNs,
confusion counts by involvement and family, and reasons for mistakes.
Artifacts default to `experiments/optimization/runs/group_arq`; use a new
`--output` for further runs. No production or held-out changes.

### Private cognitive questions (A/C/Q2)

```bash
python -m experiments.optimization.run_abc --experiment cognitive-private --dry-run
python -m experiments.optimization.run_abc --experiment cognitive-private --repeats 1
```

A is the unchanged private baseline and C is the existing meaning-first prompt.
Q2 asks what is happening and how concerning the situation is, then retains
the original parental-attention decision question and saved-contact instruction.
It uses the same binary schema, with no extra reasoning fields. Private Gold only:
56 variants at introduction, 168 calls per repeat. Results include each arm's
confusion counts, family breakdown, paired new FNs and reasons. Artifacts default
to `experiments/optimization/runs/private_acq2`. No production or held-out changes.

### Three-arm ambiguity comparison

```bash
python -m experiments.optimization.run_abc --dry-run
python -m experiments.optimization.run_abc --repeats 3
```

A is the exact binary baseline, B appends the ambiguity instruction above,
and C instead appends: "Before assessing risk, consider whether ambiguous
words or messages may have different meanings, including ordinary everyday
interpretations." B and C are independent alternatives, not cumulative.
Three repetitions rotate order ABC / BCA / CAB (504 calls on 56 private Gold
items; 168 calls with one repeat). All three share the same cases and model.
The local ignored `experiments/optimization/runs/ambiguity_abc` directory saves
all prompts, paired decisions, reasons and evidence IDs. The report shows
per-arm, per-family and per-round counts, new FNs and exploratory safety gates.
No production prompt or held-out cases are changed or used.

### Combined ambiguity + notification threshold (C/D)

```bash
python -m experiments.optimization.run_abc --experiment combined --dry-run
python -m experiments.optimization.run_abc --experiment combined --repeats 3
```

C is the unchanged meaning-first arm from A/B/C. D combines both B/C
instructions before the decision question and replaces it with:
"Do the latest messages raise a concern that warrants notifying the parent?"
The same binary schema, model and Gold examples are used. Three repetitions
alternate CD / DC / CD (336 calls; 112 with one repeat). Artifacts are saved
locally in `experiments/optimization/runs/ambiguity_cd`. This compares the
combined intervention, not the isolated contribution of each change.
No production prompt or held-out cases are changed or used.

### Independent held-out A/C comparison

```bash
python -m experiments.optimization.run_heldout --dry-run
python -m experiments.optimization.run_heldout --repeats 3
```

The default folder is `experiments/heldout/private`, separate from Gold.
A is the production baseline and C is the exact meaning-first prompt.
The runner checks family and model-input overlap with private Gold, sends
only held-out cases to the model, displays every held-out reason, and
stores separate Gold and held-out fingerprints. Pending labels are rejected.
To use a private review directory, pass `--cases path/to/private`. An explicit
`--provisional-labels` permits scoring the proposed labels in a temporary
copy for review only; the report cannot pass the safety gate in this mode.
Never use held-out outcomes to tune a prompt; no deployment is automatic.

### Native Echo Security vs C on held-out or Gold

Use a clean local Echo checkout and its existing virtual environment:

```bash
python -m experiments.optimization.run_echo_comparison --echo-repo ../echo-v2 --dry-run
python -m experiments.optimization.run_echo_comparison --echo-repo ../echo-v2 --repeats 3
# Entire private Gold, separate output and no held-out calls:
python -m experiments.optimization.run_echo_comparison --echo-repo ../echo-v2 --dataset gold --repeats 3
```

Set `--echo-python /path/to/echo/.venv/bin/python` if necessary. The bridge
imports the actual Echo Security analyzer (no copied prompt/schema), records
the Echo Git revision, prompt version/hash and analyzer version, and uses the
same `OPENAI_MODEL` and `OPENAI_API_KEY` as C. Both arms receive the same five
held-out conversations and message IDs. Echo retains its native serialization,
Chat Completions structured output and category/role fields; C retains its
Responses API and binary schema. This is an analyzer comparison, not a
prompt-only ablation. All supplied previous messages are retained even across
days; neither production scheduler is invoked. No judge, exposure analyzer,
notification, database, or tracing upload is used. Echo caching is disabled
for this offline comparison. Three repetitions alternate EC/CE/EC, 30
nominal decisions (native Echo retries may add provider calls).
Gold mode uses the same original 56 expanded private examples (336 nominal
decisions for three repetitions; 112 for one), not held-out cases.
Echo's native payload does not serialize chat_name/is_saved_contact, so
contact variants can share an Echo input; keep them for paired comparison
and do not count them as independent production observations.
Results and the exact prompts are saved only under the ignored
`experiments/optimization/runs/heldout_echo_c` or `gold_echo_c` directory.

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
# Optional family-macro re-ranking of evaluated candidates:
python -m experiments.optimization.run_gepa --channel private --budget 500 --selection family \
  --output experiments/optimization/runs/family_500
```

Run per channel (`private` or `group`); if there are insufficient distinct
families, the experiment refuses to split rather than leaking siblings.
The deterministic split keeps contact/context variants, legacy SC01
siblings, and ET01 mirrors together. Validation is used for selection,
not an independent test. Optional `--reflection-model` (or
`OPENAI_REFLECTION_MODEL`) defaults to the same configured model.
The GEPA budget is approximate, excluding reflection and the repeated full
selected-channel Gold comparison. For 56 private examples, a budget of 150
means roughly 486 student calls plus reflection if a changed candidate is selected
with the default three repeats (150 + 2 × 3 × 56). Use --repeats 1 for a quick
comparison. If the selected instructions equal the baseline, report no_change
and skip all comparison/held-out calls.

The search metric is binary decision correctness. Evidence feedback is
recorded separately. Each evaluated candidate's validation scores, FN/FP,
family macro scores, parents and metric-call budget are reported. Optional
`--selection family` re-ranks fully evaluated candidates by equal-family
macro validation accuracy (ties: fewer FNs, then earlier candidate); it
does not change GEPA's internal search objective. Default is GEPA's variant
accuracy. The same split is preserved for comparison with previous runs.

After the search, if the selected instructions changed, baseline and
candidate are run repeatedly on every selected-channel Gold variant,
producing confusion counts, per-round and per-family scores and per-case
decision/evidence comparisons. The candidate is rejected for
operational errors, new FNs, increased FN/FP counts, reduced evidence-pass
count, reduced family macro accuracy, or lack of FP improvement on Gold. Correlated variants are not
independent production samples.

Artifacts (`baseline.txt`, `candidate.txt`, `report.json`) are written to
an ignored local directory; use `--output experiments/optimization/runs/second`
for a new run. Candidate instructions can contain conversation excerpts:
review them, and do not commit raw optimization artifacts.

For a separate approved, de-identified held-out set, pass
`--heldout /path/to/heldout`. It is evaluated only after selection and a passing Gold gate.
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

## Offline private triage: True / False / Unsure

This is a first-stage-only experiment, not a new API or a change to the
binary product decision. It appends a narrow deferral rule to the existing
private prompt and uses a separate structured output: string decision
(`true`, `false`, `unsure`), reason, evidence IDs. Use unsure only when
specific missing context could change the decision. The existing binary
Gold labels remain unchanged.

```bash
python -m experiments.optimization.run_unsure --dry-run
python -m experiments.optimization.run_unsure
# Or compare to the prior binary A/B baseline without re-running it:
python -m experiments.optimization.run_unsure \
  --baseline-report experiments/optimization/runs/wellbeing_ab/report.json
```

The last two commands are alternatives (default output directory must be
new; use --output to repeat). Current private Gold consumes 56 model calls.
The original expanded inputs are retained, including HC01's offline
0/5/20-history sweep, so the comparison is like-for-like. No extra context
or second-stage calls are made yet.

The matrix separates positive/negative Gold from True/False/Unsure and
operational errors. Report decided coverage, deferral rate, selective
accuracy (decided only), immediate positive recall, and correct immediate
decisions over all examples. Unsure is never credited as a correct answer,
an FN, a TN, or an error. Deferred positive cases still need resolution.
Show per-family results, deferred reasons and remaining mistakes. Existing
evidence scoring applies to decided cases only; deferred evidence is checked
for validity and a latest-message citation, not against binary Gold.

An optional prior report must match dataset fingerprint, model and case
keys. Its per-case transition matrix is descriptive (separate stochastic
runs). Outputs are local and ignored. No held-out or GEPA tuning occurs.

